"""Native XML behavior, MuJoCo 4.x features, scope, authority and failures."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest
from conftest import (
    INERTIA,
    compile_mjcf,
    scalar_robot,
    write_config,
    write_urdf,
)
from PIL import Image

from urdf_mujoco_converter import ConversionError, MjcfConfig, convert


def test_native_sections_defaults_and_position_damping(tmp_path):
    config = write_config(
        tmp_path,
        """
      <compiler autolimits="true"/><option integrator="implicitfast" cone="elliptic" iterations="27" gravity="0 0 -9.8"><flag energy="enable"/></option>
      <size nuserdata="3"/><visual><global offwidth="640" offheight="480"/></visual>
      <statistic extent="2"/><default><default class="drive"><position kp="20" dampratio="0.9" inheritrange="1" forcerange="-3 3"/></default></default>
      <worldbody><body name="leader"><site name="tip" pos="0 0 0.1" size="0.01"/><camera name="cam" pos="1 0 0"/><joint name="leader" armature="0.2" stiffness="0.01"/></body></worldbody>
      <actuator><position name="servo" joint="leader" class="drive"/><general name="torque" joint="leader" gainprm="1" ctrlrange="-2 2" forcerange="-2 2"/></actuator>
      <sensor><jointpos name="position" joint="leader"/><framepos name="tip_position" objtype="site" objname="tip"/></sensor>
      <tendon><fixed name="coupling"><joint joint="leader" coef="1"/><joint joint="middle" coef="-1"/></fixed></tendon>
      <custom><numeric name="example" data="1 2 3"/></custom>
      <keyframe><key name="rest" qpos="0 0.2 0.15"/></keyframe>""",
    )
    result = convert(
        write_urdf(tmp_path, scalar_robot()), tmp_path / "out", config=config
    )
    model = compile_mjcf(result.mjcf_path)
    assert (
        model.nu,
        model.nsensor,
        model.ntendon,
        model.nkey,
        model.nuserdata,
    ) == (2, 2, 1, 1, 3)
    assert model.opt.iterations == 27
    assert model.opt.enableflags & mujoco.mjtEnableBit.mjENBL_ENERGY
    np.testing.assert_allclose(model.actuator_ctrlrange[0], [-2, 2])
    assert model.actuator_biasprm[0, 2] < 0
    tree = ET.parse(result.mjcf_path)
    assert not tree.findall(".//position[@dampratio]")
    data = mujoco.MjData(model)
    data.ctrl[0] = 0.01
    mujoco.mj_forward(model, data)
    assert data.actuator_force[0] == pytest.approx(0.2)
    assert result.metadata["simulation_profile"]["resolved_damping_ratios"]
    assert (
        result.metadata["simulation_profile"]["actuators"][0]["name"] == "servo"
    )


def test_mujoco_4_native_features_pass_through(tmp_path):
    """MuJoCo 4.x options, speculative contacts, plasticity and lighting."""
    urdf = write_urdf(
        tmp_path,
        scalar_robot().replace(
            INERTIA,
            INERTIA
            + '<collision><geometry><sphere radius=".1"/></geometry></collision>',
        ),
    )
    config = write_config(
        tmp_path,
        """
        <option integrator="discrete" solmix="series" fricmix="geometric">
          <flag speculative="enable"/>
        </option>
        <worldbody>
          <body name="leader">
            <joint name="leader" stiffness="10" springyield="0.5"/>
            <geom name="leader_collision_0_0" castshadow="false"/>
            <light name="spot" pos="0 0 1" softness="0.1"/>
          </body>
        </worldbody>""",
    )
    result = convert(urdf, tmp_path / "out", config=config)
    model = compile_mjcf(result.mjcf_path)
    assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_DISCRETE
    assert model.opt.enableflags & mujoco.mjtEnableBit.mjENBL_SPECULATIVE
    assert model.opt.solmix == mujoco.mjtSolMix.mjSOLMIX_SERIES
    assert model.opt.fricmix == mujoco.mjtFricMix.mjFRICMIX_GEOMETRIC
    assert model.jnt_springyield[0] == pytest.approx(0.5)
    assert model.geom_castshadow[0] == 0
    assert model.light_softness[0] == pytest.approx(0.1)


def test_include_resources_are_relative_and_portable(tmp_path):
    folder = tmp_path / "config"
    folder.mkdir()
    images = folder / "images"
    images.mkdir()
    Image.new("RGB", (4, 4), "red").save(images / "color.png")
    (folder / "assets.xml").write_text(
        '<mujocoinclude><asset><texture name="color" type="2d" file="images/color.png"/><material name="red" texture="color"/></asset></mujocoinclude>'
    )
    config = folder / "profile.xml"
    config.write_text(
        '<mujoco><include file="assets.xml"/><worldbody><body name="leader"><site name="s" size=".1" material="red"/></body></worldbody></mujoco>'
    )
    result = convert(
        write_urdf(tmp_path, scalar_robot()), tmp_path / "out", config=config
    )
    assert len(result.metadata["configuration"]["inputs"]) == 3
    # Loading after removing the input assets proves resource closure.
    (images / "color.png").unlink()
    (folder / "assets.xml").unlink()
    model = compile_mjcf(result.mjcf_path)
    assert model.ntex == 1
    assert not ET.parse(result.mjcf_path).findall(".//include")


def test_two_instances_remap_all_named_references(tmp_path):
    robot = ET.fromstring('<robot name="two"><link name="base"/></robot>')
    for prefix in ("a_", "b_"):
        instance = ET.fromstring("<robot>" + scalar_robot() + "</robot>")
        for node in instance.iter():
            for attr in ("name", "link", "joint"):
                if attr in node.attrib:
                    node.set(attr, prefix + node.get(attr))
        robot.extend(instance)
        mount = ET.SubElement(
            robot, "joint", name=prefix + "mount", type="fixed"
        )
        ET.SubElement(mount, "parent", link="base")
        ET.SubElement(mount, "child", link=prefix + "base")
    urdf = tmp_path / "source.urdf"
    ET.ElementTree(robot).write(urdf)
    config = write_config(
        tmp_path,
        """<default><default class="drive"><position kp="10" dampratio="1"/></default></default>
      <worldbody><body name="leader"><joint name="leader" damping=".1"/><site name="tip" size=".01"/></body></worldbody>
      <equality><joint name="mimic_middle" solref=".01 1"/></equality>
      <actuator><position name="drive" joint="leader" class="drive"/></actuator>
      <sensor><framepos name="pos" objtype="site" objname="tip"/></sensor>""",
    )
    result = convert(
        urdf,
        tmp_path / "out",
        config=[
            MjcfConfig(config, p, ("base", "leader", "middle", "follower"))
            for p in ("a_", "b_")
        ],
    )
    model = compile_mjcf(result.mjcf_path)
    assert (model.nu, model.nsensor, model.neq) == (2, 2, 4)
    for prefix in ("a_", "b_"):
        assert model.actuator(prefix + "drive").id >= 0
        assert (
            model.sensor(prefix + "pos").objid == model.site(prefix + "tip").id
        )
        assert model.joint(prefix + "leader").damping[0] == pytest.approx(0.1)


@pytest.mark.parametrize(
    "xml",
    [
        '<worldbody><body name="middle"><joint name="middle" damping="1"/></body></worldbody>',
        '<actuator><motor name="m" joint="middle"/></actuator>',
        '<sensor><framepos name="s" objtype="body" objname="middle"/></sensor>',
        '<contact><exclude body1="leader" body2="middle"/></contact>',
        '<tendon><fixed name="t"><joint joint="middle" coef="1"/></fixed></tendon>',
        '<option gravity="0 0 0"/>',
        '<default><joint damping="1"/></default>',
    ],
    ids=[
        "body-outside-scope",
        "actuator-outside-scope",
        "sensor-outside-scope",
        "contact-outside-scope",
        "tendon-outside-scope",
        "global-option-in-component",
        "unnamed-default-in-component",
    ],
)
def test_component_scope_is_enforced(tmp_path, xml):
    with pytest.raises(
        ConversionError, match="component|robot-wide|named classes"
    ):
        convert(
            write_urdf(tmp_path, scalar_robot()),
            tmp_path / "out",
            config=MjcfConfig(write_config(tmp_path, xml), bodies=("leader",)),
        )


@pytest.mark.parametrize(
    "xml",
    [
        '<worldbody><body name="new"/></worldbody>',
        '<worldbody><body name="leader" pos="1 0 0"/></worldbody>',
        '<worldbody><body name="leader"><joint name="leader" axis="1 0 0"/></body></worldbody>',
        '<worldbody><body name="leader"><inertial mass="3"/></body></worldbody>',
        '<compiler settotalmass="7"/>',
        '<compiler angle="degree"/>',
        '<compiler strippath="true"/>',
        '<default><joint range="-1 1"/></default>',
        '<equality><joint name="mimic_middle" active="false"/></equality>',
        '<option integrator="typo"/>',
        '<option timestep="nan"/>',
        '<actuator><position joint="leader" kp="nan"/></actuator>',
        '<default><equality active="false"/></default>',
        '<actuator><position name="p" joint="typo" kp="1"/></actuator>',
        "<deformable/>",
    ],
    ids=[
        "add-body",
        "override-body-pos",
        "override-joint-axis",
        "add-inertial",
        "compiler-settotalmass",
        "compiler-angle-degree",
        "compiler-strippath-true",
        "default-joint-range",
        "disable-mimic-equality",
        "invalid-integrator",
        "nan-timestep",
        "nan-actuator-kp",
        "default-equality-inactive",
        "actuator-unknown-joint",
        "deformable-section",
    ],
)
def test_failure_preserves_published_model(tmp_path, xml):
    urdf = write_urdf(tmp_path, scalar_robot())
    out = tmp_path / "out"
    previous = convert(urdf, out)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(ConversionError):
        convert(urdf, out, config=write_config(tmp_path, xml))
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    assert previous.mjcf_path.exists()


def test_overrides_unknown_names_duplicates_and_non_xml_config(tmp_path):
    urdf = write_urdf(tmp_path, scalar_robot())
    for text, error in (
        (
            '<worldbody><body name="leader"><joint name="typo" damping="1"/></body></worldbody>',
            "unknown",
        ),
        (
            '<worldbody><body name="leader"><joint name="leader" damping="1"/><joint name="leader" damping="2"/></body></worldbody>',
            "Duplicate",
        ),
        (
            '<worldbody><body name="leader"><inertial mass="2"/></body></worldbody>',
            "inertials",
        ),
    ):
        with pytest.raises(ConversionError, match=error):
            convert(urdf, tmp_path / "out", config=write_config(tmp_path, text))
    with pytest.raises(ConversionError, match="XML"):
        convert(
            urdf, tmp_path / "out", config={"bodies": {"leader": {"mass": 2}}}
        )


def test_doctype_invalid_descriptor_and_cross_component_isolation(tmp_path):
    urdf = write_urdf(tmp_path, scalar_robot())

    # XML entities / DTDs are rejected.
    dtd = tmp_path / "dtd.xml"
    dtd.write_text(
        '<!DOCTYPE mujoco><mujoco><option iterations="10"/></mujoco>'
    )
    with pytest.raises(ConversionError, match="entities/DTDs"):
        convert(urdf, tmp_path / "out", config=dtd)

    # Invalid MjcfConfig prefix / bodies types are rejected.
    valid = write_config(tmp_path, '<option iterations="10"/>')
    with pytest.raises(ConversionError, match="Invalid instance prefix"):
        convert(urdf, tmp_path / "out", config=MjcfConfig(valid, prefix="1bad"))
    with pytest.raises(ConversionError, match="tuple of URDF link names"):
        convert(
            urdf,
            tmp_path / "out",
            config=MjcfConfig(valid, bodies=["leader"]),  # type: ignore[arg-type]
        )

    # One component cannot reference another component's created object.
    c1 = write_config(
        tmp_path,
        '<worldbody><body name="leader"><site name="s1" size=".01"/></body></worldbody>',
        name="c1.xml",
    )
    c2 = write_config(
        tmp_path,
        '<sensor><framepos name="p2" objtype="site" objname="s1"/></sensor>',
        name="c2.xml",
    )
    with pytest.raises(ConversionError, match="another component"):
        convert(
            urdf,
            tmp_path / "out",
            config=[
                MjcfConfig(c1, bodies=("leader",)),
                MjcfConfig(c2, bodies=("middle",)),
            ],
        )


def test_cross_file_conflicts_and_include_cycles_fail(tmp_path):
    config = write_config(tmp_path, '<option iterations="30"/>')
    urdf = write_urdf(tmp_path, scalar_robot())
    with pytest.raises(ConversionError, match="Duplicate"):
        convert(urdf, tmp_path / "out", config=[config, config])
    config.write_text('<mujoco><include file="physics.xml"/></mujoco>')
    with pytest.raises(ConversionError, match="Cyclic"):
        convert(urdf, tmp_path / "out", config=config)


def test_shared_config_has_no_body_ownership(tmp_path):
    urdf = write_urdf(tmp_path, scalar_robot())
    shared = write_config(tmp_path, '<option iterations="35"/>')
    result = convert(
        urdf, tmp_path / "out", config=MjcfConfig(shared, bodies=())
    )
    assert compile_mjcf(result.mjcf_path).opt.iterations == 35
    shared.write_text(
        '<mujoco><worldbody><body name="leader"><joint name="leader" damping="2"/></body></worldbody></mujoco>'
    )
    with pytest.raises(ConversionError, match="outside component"):
        convert(urdf, tmp_path / "out", config=MjcfConfig(shared, bodies=()))


def test_shared_defaults_cannot_implicitly_change_component_physics(tmp_path):
    config = write_config(tmp_path, '<default><joint damping="1"/></default>')
    with pytest.raises(ConversionError, match="named classes"):
        convert(
            write_urdf(tmp_path, scalar_robot()),
            tmp_path / "out",
            config=MjcfConfig(config, bodies=()),
        )

"""Link frames, inertials, primitive geometries, contacts and URDF materials."""

import mujoco
import numpy as np
import pytest
import trimesh
from conftest import (
    INERTIA,
    compile_mjcf,
    scalar_robot,
    write_config,
    write_urdf,
)
from scipy.spatial.transform import Rotation

from urdf_mujoco_converter import ConversionError, convert


def test_frames_inertia_and_visual_filtering(tmp_path):
    tensor = (
        '<inertial><origin xyz=".1 .2 .3" rpy=".2 .3 .4"/><mass value="2"/>'
        '<inertia ixx=".03" iyy=".04" izz=".05" ixy=".001" ixz=".002" iyz=".003"/>'
        "</inertial>"
    )
    content = (
        f'<link name="base"/><link name="tip">{tensor}'
        '<visual><origin xyz="0 0 .2"/><geometry><box size=".2 .4 .6"/></geometry></visual>'
        '<collision><geometry><sphere radius=".1"/></geometry></collision></link>'
        '<joint name="mount" type="fixed"><parent link="base"/><child link="tip"/>'
        '<origin xyz="1 2 3" rpy=".1 .2 .3"/></joint>'
    )
    result = convert(write_urdf(tmp_path, content), tmp_path / "out")
    model = compile_mjcf(result.mjcf_path)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    tip = model.body("tip").id
    np.testing.assert_allclose(data.xpos[tip], [1, 2, 3])
    np.testing.assert_allclose(
        data.xmat[tip].reshape(3, 3),
        Rotation.from_euler("xyz", [0.1, 0.2, 0.3]).as_matrix(),
    )
    np.testing.assert_allclose(model.body_ipos[tip], [0.1, 0.2, 0.3])
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, model.body_iquat[tip])
    inertia = (
        rotation.reshape(3, 3)
        @ np.diag(model.body_inertia[tip])
        @ rotation.reshape(3, 3).T
    )
    expected_rotation = Rotation.from_euler("xyz", [0.2, 0.3, 0.4]).as_matrix()
    expected = (
        expected_rotation
        @ np.array(
            [[0.03, 0.001, 0.002], [0.001, 0.04, 0.003], [0.002, 0.003, 0.05]]
        )
        @ expected_rotation.T
    )
    np.testing.assert_allclose(inertia, expected, atol=1e-10)
    assert model.geom_contype.tolist() == [0, 1]
    assert model.geom_conaffinity.tolist() == [0, 1]
    assert model.geom_group.tolist() == [2, 3]
    assert model.body("base").id > 0
    assert result.metadata["joints"]["mount"]["mjcf_joints"] == []


def test_zero_mass_zero_inertia_fixed_frame_is_allowed(tmp_path):
    content = (
        '<link name="base"/><link name="mount">'
        '<inertial><mass value="0"/>'
        '<inertia ixx="0" iyy="0" izz="0" ixy="0" ixz="0" iyz="0"/></inertial>'
        "</link>"
        '<joint name="j" type="fixed"><parent link="base"/><child link="mount"/></joint>'
    )
    result = convert(write_urdf(tmp_path, content), tmp_path / "out")
    model = compile_mjcf(result.mjcf_path)
    assert model.body("mount").mass[0] == 0.0


@pytest.mark.parametrize(
    "inertial_xml,match",
    [
        ('<inertial><mass value="1"/></inertial>', "requires mass and inertia"),
        (
            '<inertial><mass value="-1"/>'
            '<inertia ixx=".02" iyy=".03" izz=".04" ixy="0" ixz="0" iyz="0"/></inertial>',
            "invalid mass/inertia",
        ),
        (
            '<inertial><mass value="1"/>'
            '<inertia ixx=".02" iyy=".03" izz="1" ixy="0" ixz="0" iyz="0"/></inertial>',
            "invalid mass/inertia",
        ),
        (
            '<inertial><mass value="0"/>'
            '<inertia ixx=".02" iyy=".03" izz=".04" ixy="0" ixz="0" iyz="0"/></inertial>',
            "invalid mass/inertia",
        ),
    ],
    ids=[
        "missing-inertia-tensor",
        "negative-mass",
        "triangle-inequality-violation",
        "zero-mass-nonzero-inertia",
    ],
)
def test_invalid_inertials_are_rejected(tmp_path, inertial_xml, match):
    content = f'<link name="base">{inertial_xml}</link>'
    with pytest.raises(ConversionError, match=match):
        convert(write_urdf(tmp_path, content), tmp_path / "out")


def test_massless_moving_link_fails_compilation(tmp_path):
    with pytest.raises(ConversionError, match="MuJoCo compilation failed"):
        convert(
            write_urdf(tmp_path, scalar_robot().replace(INERTIA, "")),
            tmp_path / "out",
        )


def test_primitive_geometries_box_sphere_cylinder(tmp_path):
    content = (
        '<link name="base">'
        '<collision><geometry><box size="0.4 0.6 0.8"/></geometry></collision>'
        '<collision><geometry><sphere radius="0.25"/></geometry></collision>'
        '<collision><geometry><cylinder radius="0.15" length="0.5"/></geometry></collision>'
        "</link>"
    )
    result = convert(write_urdf(tmp_path, content), tmp_path / "out")
    model = compile_mjcf(result.mjcf_path)
    assert model.ngeom == 3
    assert model.geom_type.tolist() == [
        mujoco.mjtGeom.mjGEOM_BOX,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        mujoco.mjtGeom.mjGEOM_CYLINDER,
    ]
    np.testing.assert_allclose(model.geom_size[0], [0.2, 0.3, 0.4])
    np.testing.assert_allclose(model.geom_size[1, 0], 0.25)
    np.testing.assert_allclose(model.geom_size[2, :2], [0.15, 0.25])


@pytest.mark.parametrize(
    "geometry_xml,match",
    [
        ("<geometry/>", "exactly one geometry"),
        (
            '<geometry><box size="1 1 1"/><sphere radius="1"/></geometry>',
            "exactly one geometry",
        ),
        (
            '<geometry><capsule radius="1" length="1"/></geometry>',
            "Unsupported geometry",
        ),
        ('<geometry><box size="1 0 1"/></geometry>', "must be positive"),
        ('<geometry><sphere radius="-0.1"/></geometry>', "must be positive"),
        (
            '<geometry><cylinder radius="0.1" length="0"/></geometry>',
            "must be positive",
        ),
    ],
    ids=[
        "empty-geometry",
        "multiple-shapes",
        "unsupported-primitive",
        "zero-box-size",
        "negative-sphere-radius",
        "zero-cylinder-length",
    ],
)
def test_invalid_primitive_geometries_are_rejected(
    tmp_path, geometry_xml, match
):
    content = f'<link name="base"><visual>{geometry_xml}</visual></link>'
    with pytest.raises(ConversionError, match=match):
        convert(write_urdf(tmp_path, content), tmp_path / "out")


def test_contact_overrides_and_exclusions(tmp_path):
    urdf = write_urdf(
        tmp_path,
        scalar_robot().replace(
            INERTIA,
            INERTIA
            + '<collision><geometry><sphere radius=".1"/></geometry></collision>',
        ),
    )
    result = convert(
        urdf,
        tmp_path / "out",
        config=write_config(
            tmp_path,
            '<worldbody><body name="leader">'
            '<geom name="leader_collision_0_0" friction="0.5 0.01 0.001" condim="4"/>'
            "</body></worldbody>"
            '<contact><exclude body1="leader" body2="middle"/></contact>',
        ),
    )
    model = compile_mjcf(result.mjcf_path)
    np.testing.assert_allclose(model.geom_friction[0], [0.5, 0.01, 0.001])
    assert model.geom_condim[0] == 4
    assert model.nexclude == 1


def test_robot_level_urdf_material_and_undefined_material_error(tmp_path):
    content = (
        '<material name="paint"><color rgba="0.2 0.4 0.6 1"/></material>'
        '<link name="base"><visual><geometry><box size=".2 .2 .2"/></geometry>'
        '<material name="paint"/></visual></link>'
    )
    result = convert(write_urdf(tmp_path, content), tmp_path / "out")
    model = compile_mjcf(result.mjcf_path)
    np.testing.assert_allclose(
        model.mat_rgba[model.geom_matid[0]], [0.2, 0.4, 0.6, 1.0]
    )
    bad = (
        '<link name="base"><visual><geometry><box size=".2 .2 .2"/></geometry>'
        '<material name="missing"/></visual></link>'
    )
    with pytest.raises(ConversionError, match="Undefined material"):
        convert(write_urdf(tmp_path, bad, name="bad.urdf"), tmp_path / "out2")


def test_explicit_urdf_material_overrides_vertex_colors(tmp_path):
    mesh = trimesh.creation.box()
    colors = np.tile([255, 0, 0, 255], (len(mesh.vertices), 1))
    colors[0] = [0, 0, 255, 255]
    mesh.visual.vertex_colors = colors
    mesh.export(tmp_path / "colored.glb")
    urdf = write_urdf(
        tmp_path,
        '<link name="base"><visual><geometry><mesh filename="colored.glb"/></geometry>'
        '<material name="override"><color rgba="0 1 0 1"/></material></visual></link>',
    )
    result = convert(urdf, tmp_path / "out")
    model = compile_mjcf(result.mjcf_path)
    np.testing.assert_allclose(
        model.mat_rgba[model.geom_matid[0]], [0, 1, 0, 1]
    )

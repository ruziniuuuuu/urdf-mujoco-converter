import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import pytest
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

from urdf_mujoco_converter import ConversionError, convert

INERTIA = '<inertial><mass value="1"/><inertia ixx="0.02" iyy="0.03" izz="0.04" ixy="0" ixz="0" iyz="0"/></inertial>'


def source(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "source.urdf"
    path.write_text(f'<robot name="test">{content}</robot>')
    return path


def config_file(tmp_path: Path, xml: str) -> Path:
    path = tmp_path / "physics.xml"
    path.write_text("<mujoco>" + xml + "</mujoco>")
    return path


def scalar_robot(kind="revolute", mimic=True) -> str:
    result = '<link name="base"/>'
    for index, name in enumerate(("leader", "middle", "follower")):
        result += f'<link name="{name}">{INERTIA}</link><joint name="{name}" type="{kind}"><parent link="base"/><child link="{name}"/><origin xyz="{index} 0 0"/><axis xyz="0 0 2"/><limit lower="-2" upper="2" effort="10" velocity="3"/>'
        if mimic and index:
            target = "leader" if index == 1 else "middle"
            result += f'<mimic joint="{target}" multiplier="{-0.5 if index == 1 else 1.25}" offset="{0.2 if index == 1 else -0.1}"/>'
        result += "</joint>"
    return result


@pytest.mark.parametrize("kind", ["revolute", "prismatic"])
def test_mimic_chain_metadata_and_dynamics(tmp_path, kind):
    result = convert(
        source(tmp_path, scalar_robot(kind)),
        tmp_path / "out",
        config=config_file(
            tmp_path,
            '<worldbody><body name="leader"><joint name="leader" damping="0.3" armature="0.01"/></body></worldbody><equality><joint name="mimic_middle" solref="0.002 1"/></equality>',
        ),
    )
    model = mujoco.MjModel.from_xml_path(str(result.mjcf_path))
    assert model.neq == 2
    np.testing.assert_allclose(
        model.eq_data[:, :5], [[0.2, -0.5, 0, 0, 0], [-0.1, 1.25, 0, 0, 0]]
    )
    np.testing.assert_allclose(model.eq_solref[0], [0.002, 1])
    assert model.dof_damping[0] == 0.3
    assert model.dof_armature[0] == 0.01
    data = mujoco.MjData(model)
    model.opt.gravity[:] = 0
    for _ in range(1000):
        mujoco.mj_step(model, data)
    leader, middle, follower = data.qpos
    assert abs(middle - (0.2 - 0.5 * leader)) < 1e-5
    assert abs(follower - (-0.1 + 1.25 * middle)) < 1e-5
    metadata = json.loads(result.metadata_path.read_text())
    assert metadata == result.metadata
    assert metadata["joints"]["leader"] == {
        "urdf_type": kind,
        "mjcf_joints": ["leader"],
        "source_limits": {"effort": 10.0, "velocity": 3.0},
    }
    assert any(
        item.code == "source_limits_metadata_only"
        for item in result.diagnostics
    )


def test_frames_inertia_and_visual_filtering(tmp_path):
    tensor = '<inertial><origin xyz=".1 .2 .3" rpy=".2 .3 .4"/><mass value="2"/><inertia ixx=".03" iyy=".04" izz=".05" ixy=".001" ixz=".002" iyz=".003"/></inertial>'
    content = f'<link name="base"/><link name="tip">{tensor}<visual><origin xyz="0 0 .2"/><geometry><box size=".2 .4 .6"/></geometry></visual><collision><geometry><sphere radius=".1"/></geometry></collision></link><joint name="mount" type="fixed"><parent link="base"/><child link="tip"/><origin xyz="1 2 3" rpy=".1 .2 .3"/></joint>'
    result = convert(source(tmp_path, content), tmp_path / "out")
    model = mujoco.MjModel.from_xml_path(str(result.mjcf_path))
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
    assert model.body("base").id > 0
    assert result.metadata["joints"]["mount"]["mjcf_joints"] == []


@pytest.mark.parametrize("kind", ["planar", "floating", "unknown"])
def test_unsupported_joints_are_errors(tmp_path, kind):
    with pytest.raises(ConversionError, match="unsupported URDF type"):
        convert(source(tmp_path, scalar_robot(kind)), tmp_path / "out")


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda s: s.replace('joint="leader"', 'joint="follower"'), "cycle"),
        (
            lambda s: s.replace('joint="leader"', 'joint="missing"'),
            "existing scalar",
        ),
        (lambda s: s.replace('izz="0.04"', 'izz="1"'), "invalid mass/inertia"),
        (
            lambda s: s.replace('xyz="0 0 2"', 'xyz="0 0 0"'),
            "axis must be nonzero",
        ),
        (
            lambda s: s.replace('lower="-2"', 'lower="3"'),
            "lower must be smaller",
        ),
    ],
)
def test_semantic_errors(tmp_path, mutation, match):
    with pytest.raises(ConversionError, match=match):
        convert(source(tmp_path, mutation(scalar_robot())), tmp_path / "out")


def test_massless_moving_link_fails_compilation(tmp_path):
    with pytest.raises(ConversionError, match="MuJoCo compilation failed"):
        convert(
            source(tmp_path, scalar_robot().replace(INERTIA, "")),
            tmp_path / "out",
        )


def test_overrides_unknown_names_and_duplicates(tmp_path):
    urdf = source(tmp_path, scalar_robot())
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
            convert(urdf, tmp_path / "out", config=config_file(tmp_path, text))
    with pytest.raises(ConversionError, match="XML"):
        convert(
            urdf, tmp_path / "out", config={"bodies": {"leader": {"mass": 2}}}
        )


def test_failed_reconversion_preserves_owned_output(tmp_path):
    urdf = source(tmp_path, scalar_robot())
    output = tmp_path / "out"
    result = convert(urdf, output)
    original = result.mjcf_path.read_bytes()
    (output / "old-owned-file").write_text("stale")
    urdf.write_text(
        urdf.read_text().replace('type="revolute"', 'type="planar"')
    )
    with pytest.raises(ConversionError):
        convert(urdf, output)
    assert result.mjcf_path.read_bytes() == original
    source(tmp_path, scalar_robot())
    convert(urdf, output)
    assert not (output / "old-owned-file").exists()
    unowned = tmp_path / "unowned"
    unowned.mkdir()
    (unowned / "important").write_text("keep")
    with pytest.raises(ConversionError, match="unowned"):
        convert(urdf, unowned)
    assert (unowned / "important").read_text() == "keep"
    with pytest.raises(ConversionError, match="contain the source"):
        convert(urdf, tmp_path)


@pytest.mark.parametrize("extension", ["obj", "stl", "glb"])
def test_mesh_scene_geometry_and_resource_closure(tmp_path, extension):
    mesh = trimesh.creation.box(extents=[0.2, 0.4, 0.6])
    mesh.apply_translation([0.3, 0.1, -0.1])
    asset = tmp_path / f"box.{extension}"
    mesh.export(asset)
    urdf = source(
        tmp_path,
        f'<link name="base"><visual><geometry><mesh filename="package://robot/box.{extension}" scale="2 1 .5"/></geometry></visual><collision><geometry><mesh filename="box.{extension}" scale="2 1 .5"/></geometry></collision></link>',
    )
    result = convert(urdf, tmp_path / "out", packages={"robot": tmp_path})
    tree = ET.parse(result.mjcf_path)
    for node in tree.findall(".//asset/mesh"):
        exported = trimesh.load_mesh(
            result.mjcf_path.parent / node.get("file"), process=False
        )
        np.testing.assert_allclose(
            exported.bounds, mesh.bounds * [2, 1, 0.5], atol=1e-7
        )
    asset.unlink()
    mujoco.MjModel.from_xml_path(str(result.mjcf_path))
    assert not (result.mjcf_path.parent / "assets").exists()


def test_glb_instances_and_png_texture(tmp_path):
    mesh = trimesh.creation.box()
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=np.zeros((len(mesh.vertices), 2)),
        material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=[255, 128, 64, 255],
            baseColorTexture=Image.new("RGB", (4, 4), "red"),
        ),
    )
    scene = trimesh.Scene()
    scene.add_geometry(mesh, node_name="first")
    transform = np.eye(4)
    transform[:3, 3] = [2, 0, 0]
    scene.add_geometry(mesh, node_name="second", transform=transform)
    scene.export(tmp_path / "scene.glb")
    urdf = source(
        tmp_path,
        '<link name="base"><visual><geometry><mesh filename="scene.glb"/></geometry></visual></link>',
    )
    result = convert(urdf, tmp_path / "out")
    tree = ET.parse(result.mjcf_path)
    assert len(tree.findall(".//geom")) == 2
    bounds = []
    for node in tree.findall(".//asset/mesh"):
        bounds.append(
            trimesh.load_mesh(result.mjcf_path.parent / node.get("file")).bounds
        )
    np.testing.assert_allclose(np.max(bounds, axis=(0, 1)), [2.5, 0.5, 0.5])
    assert len(tree.findall(".//texture")) == 2
    assert all(
        (result.mjcf_path.parent / item.get("file")).is_file()
        for item in tree.findall(".//texture")
    )
    assert not any(
        d.code == "material_approximation" for d in result.diagnostics
    )


def test_concave_collision_requires_explicit_hull(tmp_path):
    mesh = trimesh.util.concatenate(
        [
            trimesh.creation.box(),
            trimesh.creation.box(
                transform=trimesh.transformations.translation_matrix([2, 0, 0])
            ),
        ]
    )
    mesh.export(tmp_path / "concave.stl")
    urdf = source(
        tmp_path,
        '<link name="base"><collision><geometry><mesh filename="concave.stl"/></geometry></collision></link>',
    )
    with pytest.raises(ConversionError, match="closed convex"):
        convert(urdf, tmp_path / "out")
    result = convert(urdf, tmp_path / "out", allow_convex_hull=True)
    assert any(d.code == "collision_convex_hull" for d in result.diagnostics)
    mesh_file = next((tmp_path / "out" / "meshes").iterdir())
    assert trimesh.load_mesh(mesh_file).is_convex


def test_package_escape_is_rejected(tmp_path):
    urdf = source(
        tmp_path,
        '<link name="base"><visual><geometry><mesh filename="package://robot/../escape.stl"/></geometry></visual></link>',
    )
    with pytest.raises(ConversionError, match="escapes its root"):
        convert(urdf, tmp_path / "out", packages={"robot": tmp_path})


def test_triangle_texture_and_nonuniform_normals(tmp_path):
    vertices = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 1]])
    mesh = trimesh.Trimesh(vertices, [[0, 1, 2]], process=False)
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=np.array([[0.0, 0], [1, 0], [0, 1]]),
        material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.new("RGB", (4, 4), "blue")
        ),
    )
    mesh.export(tmp_path / "triangle.glb")
    urdf = source(
        tmp_path,
        '<link name="base"><visual><geometry><mesh filename="triangle.glb" scale="-2 3 .5"/></geometry></visual></link>',
    )
    result = convert(urdf, tmp_path / "out")
    exported = trimesh.load_mesh(
        next((tmp_path / "out/meshes").iterdir()), process=False
    )
    expected = trimesh.Trimesh(
        vertices * [-2, 3, 0.5], [[2, 1, 0]], process=False
    )
    np.testing.assert_allclose(exported.area, expected.area)
    np.testing.assert_allclose(exported.bounds, expected.bounds)
    np.testing.assert_allclose(
        exported.vertex_normals,
        np.tile(expected.face_normals[0], (len(exported.vertices), 1)),
        atol=1e-7,
    )
    assert any(
        d.code == "visual_triangle_subdivision" for d in result.diagnostics
    )
    assert exported.vertices.shape[0] >= 4


def test_obj_material_texture_missing_is_not_silent(tmp_path):
    mesh = trimesh.creation.box()
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=np.zeros((len(mesh.vertices), 2)),
        material=trimesh.visual.material.SimpleMaterial(
            image=Image.new("RGB", (4, 4), "red")
        ),
    )
    mesh.export(tmp_path / "textured.obj")
    urdf = source(
        tmp_path,
        '<link name="base"><visual><geometry><mesh filename="textured.obj"/></geometry></visual></link>',
    )
    result = convert(urdf, tmp_path / "out")
    before = result.mjcf_path.read_bytes()
    assert list((tmp_path / "out/textures").glob("*.png"))
    next(tmp_path.glob("*.png")).unlink()
    with pytest.raises(ConversionError, match="material resources"):
        convert(urdf, tmp_path / "out")
    assert result.mjcf_path.read_bytes() == before
    assert not list(tmp_path.glob(".out.stage-*"))
    assert not (tmp_path / ".out.conversion.lock").exists()


def test_output_cannot_replace_a_different_model(tmp_path):
    urdf = source(tmp_path, scalar_robot())
    convert(urdf, tmp_path / "out")
    another = tmp_path / "another.urdf"
    another.write_bytes(urdf.read_bytes())
    with pytest.raises(ConversionError, match="different source"):
        convert(another, tmp_path / "out")


def test_contact_overrides_and_exclusions(tmp_path):
    urdf = source(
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
        config=config_file(
            tmp_path,
            '<worldbody><body name="leader"><geom name="leader_collision_0_0" friction="0.5 0.01 0.001" condim="4"/></body></worldbody><contact><exclude body1="leader" body2="middle"/></contact>',
        ),
    )
    model = mujoco.MjModel.from_xml_path(str(result.mjcf_path))
    np.testing.assert_allclose(model.geom_friction[0], [0.5, 0.01, 0.001])
    assert model.geom_condim[0] == 4
    assert model.nexclude == 1


def test_explicit_urdf_material_overrides_vertex_colors(tmp_path):
    mesh = trimesh.creation.box()
    colors = np.tile([255, 0, 0, 255], (len(mesh.vertices), 1))
    colors[0] = [0, 0, 255, 255]
    mesh.visual.vertex_colors = colors
    mesh.export(tmp_path / "colored.glb")
    urdf = source(
        tmp_path,
        '<link name="base"><visual><geometry><mesh filename="colored.glb"/></geometry><material name="override"><color rgba="0 1 0 1"/></material></visual></link>',
    )
    result = convert(urdf, tmp_path / "out")
    model = mujoco.MjModel.from_xml_path(str(result.mjcf_path))
    np.testing.assert_allclose(
        model.mat_rgba[model.geom_matid[0]], [0, 1, 0, 1]
    )

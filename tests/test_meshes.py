"""Mesh export, resource resolution, collision convexity and texture dedup."""

import json
import struct
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import trimesh
from conftest import compile_mjcf, write_urdf
from PIL import Image

from urdf_mujoco_converter import ConversionError, convert


def _edit_glb(path, edit):
    data = path.read_bytes()
    length = struct.unpack_from("<I", data, 12)[0]
    header = json.loads(data[20 : 20 + length])
    edit(header)
    chunk = json.dumps(header).encode()
    chunk += b" " * (-len(chunk) % 4)
    tail = data[20 + length :]
    path.write_bytes(
        struct.pack(
            "<4sIIII",
            b"glTF",
            2,
            20 + len(chunk) + len(tail),
            len(chunk),
            0x4E4F534A,
        )
        + chunk
        + tail
    )


@pytest.mark.parametrize("extension", ["obj", "stl", "glb"])
def test_mesh_scene_geometry_and_resource_closure(tmp_path, extension):
    mesh = trimesh.creation.box(extents=[0.2, 0.4, 0.6])
    mesh.apply_translation([0.3, 0.1, -0.1])
    asset = tmp_path / f"box.{extension}"
    mesh.export(asset)
    urdf = write_urdf(
        tmp_path,
        f'<link name="base"><visual><geometry>'
        f'<mesh filename="package://robot/box.{extension}" scale="2 1 .5"/>'
        f"</geometry></visual><collision><geometry>"
        f'<mesh filename="box.{extension}" scale="2 1 .5"/>'
        "</geometry></collision></link>",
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
    compile_mjcf(result.mjcf_path)
    assert not (result.mjcf_path.parent / "assets").exists()


def test_glb_instances_share_deduplicated_texture(tmp_path):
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
    urdf = write_urdf(
        tmp_path,
        '<link name="base"><visual><geometry><mesh filename="scene.glb"/></geometry></visual></link>',
    )
    result = convert(urdf, tmp_path / "out")
    tree = ET.parse(result.mjcf_path)
    assert len(tree.findall(".//geom")) == 2
    bounds = [
        trimesh.load_mesh(result.mjcf_path.parent / node.get("file")).bounds
        for node in tree.findall(".//asset/mesh")
    ]
    np.testing.assert_allclose(np.max(bounds, axis=(0, 1)), [2.5, 0.5, 0.5])
    assert len(tree.findall(".//texture")) == 1
    assert len(tree.findall(".//material")) == 1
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
    urdf = write_urdf(
        tmp_path,
        '<link name="base"><collision><geometry><mesh filename="concave.stl"/></geometry></collision></link>',
    )
    with pytest.raises(ConversionError, match="closed convex"):
        convert(urdf, tmp_path / "out")
    result = convert(urdf, tmp_path / "out", allow_convex_hull=True)
    assert any(d.code == "collision_convex_hull" for d in result.diagnostics)
    mesh_file = next((tmp_path / "out" / "meshes").iterdir())
    assert trimesh.load_mesh(mesh_file).is_convex


@pytest.mark.parametrize(
    "filename,packages,match",
    [
        ("package://robot/../escape.stl", True, "escapes its root"),
        ("package://unknown/box.stl", False, "Unmapped package URI"),
        ("http://example.com/box.stl", False, "Only local paths"),
        ("missing.stl", False, "Missing resource"),
    ],
    ids=[
        "package-escape",
        "unmapped-package",
        "network-uri",
        "missing-file",
    ],
)
def test_resource_resolution_errors(tmp_path, filename, packages, match):
    urdf = write_urdf(
        tmp_path,
        f'<link name="base"><visual><geometry><mesh filename="{filename}"/></geometry></visual></link>',
    )
    with pytest.raises(ConversionError, match=match):
        convert(
            urdf,
            tmp_path / "out",
            packages={"robot": tmp_path} if packages else None,
        )


def test_unsupported_mesh_format_and_zero_scale(tmp_path):
    (tmp_path / "part.dae").write_text("<COLLADA/>")
    urdf_dae = write_urdf(
        tmp_path,
        '<link name="base"><visual><geometry><mesh filename="part.dae"/></geometry></visual></link>',
        name="dae.urdf",
    )
    with pytest.raises(ConversionError, match="supported mesh formats"):
        convert(urdf_dae, tmp_path / "out1")

    trimesh.creation.box().export(tmp_path / "box.stl")
    urdf_scale = write_urdf(
        tmp_path,
        '<link name="base"><visual><geometry><mesh filename="box.stl" scale="1 0 1"/></geometry></visual></link>',
        name="scale.urdf",
    )
    with pytest.raises(ConversionError, match="scale must be nonzero"):
        convert(urdf_scale, tmp_path / "out2")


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
    urdf = write_urdf(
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
    urdf = write_urdf(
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


def test_uniform_and_varying_vertex_colors(tmp_path):
    mesh = trimesh.creation.box()
    mesh.visual.vertex_colors = np.tile(
        [64, 128, 192, 255], (len(mesh.vertices), 1)
    )
    mesh.export(tmp_path / "uniform.glb")
    urdf_ok = write_urdf(
        tmp_path,
        '<link name="base"><visual><geometry><mesh filename="uniform.glb"/></geometry></visual></link>',
        name="ok.urdf",
    )
    result = convert(urdf_ok, tmp_path / "out_ok")
    model = compile_mjcf(result.mjcf_path)
    np.testing.assert_allclose(
        model.mat_rgba[model.geom_matid[0]],
        [64 / 255, 128 / 255, 192 / 255, 1.0],
        atol=1e-5,
    )

    colors = np.tile([255, 0, 0, 255], (len(mesh.vertices), 1))
    colors[0] = [0, 0, 255, 255]
    mesh.visual.vertex_colors = colors
    mesh.export(tmp_path / "varying.glb")
    urdf_bad = write_urdf(
        tmp_path,
        '<link name="base"><visual><geometry><mesh filename="varying.glb"/></geometry></visual></link>',
        name="bad.urdf",
    )
    with pytest.raises(ConversionError, match="varying vertex/face colors"):
        convert(urdf_bad, tmp_path / "out_bad")


@pytest.mark.parametrize(
    "edit,match",
    [
        (
            lambda h: h.update(animations=[{"channels": []}]),
            "skinned, animated",
        ),
        (lambda h: h.update(skins=[{"joints": [0]}]), "skinned, animated"),
        (
            lambda h: h.update(
                extensionsRequired=["KHR_draco_mesh_compression"]
            ),
            "required GLB extensions",
        ),
        (
            lambda h: h["buffers"][0].update(uri="external.bin"),
            "embed its buffers",
        ),
    ],
    ids=["animated", "skinned", "required-extension", "external-buffer"],
)
def test_glb_static_restrictions(tmp_path, edit, match):
    glb = tmp_path / "asset.glb"
    trimesh.creation.box().export(glb)
    _edit_glb(glb, edit)
    urdf = write_urdf(
        tmp_path,
        '<link name="base"><visual><geometry><mesh filename="asset.glb"/></geometry></visual></link>',
    )
    with pytest.raises(ConversionError, match=match):
        convert(urdf, tmp_path / "out")


def test_texture_reuse_preserves_color_pixels_alpha_and_dimensions(tmp_path):
    """Equal images share storage without conflating different materials."""
    images = [
        Image.new("RGB", (4, 4), "red"),
        Image.new("RGBA", (4, 4), "red"),
        Image.new("RGBA", (4, 4), "red"),
        Image.new("RGBA", (8, 2), "red"),
        Image.new("RGBA", (4, 4), (255, 0, 0, 128)),
    ]
    images[2].putpixel((0, 0), (0, 0, 255, 255))
    visuals = []
    for index, image in enumerate(images):
        image.save(tmp_path / f"image_{index}.png")
        factor = ".5 1 1 1" if index == 1 else "1 1 1 1"
        visuals.append(
            f'<visual><origin xyz="{index} 0 0"/>'
            '<geometry><box size=".1 .1 .1"/></geometry>'
            f'<material name="material_{index}"><color rgba="{factor}"/>'
            f'<texture filename="image_{index}.png"/></material></visual>'
        )
    result = convert(
        write_urdf(
            tmp_path, '<link name="base">' + "".join(visuals) + "</link>"
        ),
        tmp_path / "out",
    )
    tree = ET.parse(result.mjcf_path)
    textures = tree.findall("asset/texture")
    materials = tree.findall("asset/material")
    assert len(textures) == 4
    assert len(materials) == len(images)
    assert materials[0].get("texture") == materials[1].get("texture")
    assert materials[0].get("rgba") != materials[1].get("rgba")
    actual = {
        (image.size, image.tobytes())
        for node in textures
        for image in [Image.open(result.mjcf_path.parent / node.get("file"))]
    }
    expected = {
        (image.size, image.convert("RGBA").tobytes()) for image in images
    }
    assert actual == expected
    model = compile_mjcf(result.mjcf_path)
    assert model.ntex == 4
    assert model.ngeom == 5

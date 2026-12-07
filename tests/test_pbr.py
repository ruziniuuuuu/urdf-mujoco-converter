import json
import struct
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest
import trimesh
from PIL import Image

from urdf_mujoco_converter import ConversionError, convert


def write_asset(tmp_path, material, *, uv=True):
    mesh = trimesh.creation.box()
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=np.zeros((len(mesh.vertices), 2)) if uv else None,
        material=material,
    )
    mesh.export(tmp_path / "mesh.glb")
    source = tmp_path / "robot.urdf"
    source.write_text(
        '<robot name="pbr"><link name="base"><visual><geometry>'
        '<mesh filename="mesh.glb"/></geometry></visual></link></robot>'
    )
    return source


def edit_glb(path, edit):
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


@pytest.mark.parametrize(
    "factors",
    [
        {},
        {"metallicFactor": 0.8, "roughnessFactor": 0.2},
        {"metallicFactor": 0.0, "roughnessFactor": 0.0},
    ],
)
def test_pbr_factors_and_defaults(tmp_path, factors):
    source = write_asset(
        tmp_path, trimesh.visual.material.PBRMaterial(**factors)
    )
    result = convert(source, tmp_path / "out")
    model = mujoco.MjModel.from_xml_path(str(result.mjcf_path))
    np.testing.assert_allclose(
        model.mat_metallic, [factors.get("metallicFactor", 1)]
    )
    np.testing.assert_allclose(
        model.mat_roughness, [factors.get("roughnessFactor", 1)]
    )
    assert not result.diagnostics


def test_pbr_texture_channels_and_compiled_roles(tmp_path):
    packed = np.array(
        [[[17, 51, 204], [99, 127, 64]], [[33, 200, 0], [42, 0, 255]]],
        dtype=np.uint8,
    )
    color = np.array(
        [
            [[80, 120, 160, 0], [255, 0, 0, 255]],
            [[0, 255, 0, 128], [0, 0, 255, 255]],
        ],
        dtype=np.uint8,
    )
    normal = np.array(
        [
            [[128, 160, 250], [150, 128, 250]],
            [[100, 128, 250], [128, 100, 250]],
        ],
        dtype=np.uint8,
    )
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(color),
        metallicRoughnessTexture=Image.fromarray(packed),
        occlusionTexture=Image.fromarray(packed),
        normalTexture=Image.fromarray(normal),
        metallicFactor=0.8,
        roughnessFactor=0.2,
    )
    result = convert(write_asset(tmp_path, material), tmp_path / "out")
    root = ET.parse(result.mjcf_path)
    mat = root.find(".//asset/material")
    assert "texture" not in mat.attrib
    textures = {
        item.get("name"): item for item in root.findall(".//asset/texture")
    }
    expected = {
        "rgb": color[:, :, :3],
        "roughness": packed[:, :, 1],
        "metallic": packed[:, :, 2],
        "occlusion": packed[:, :, 0],
        "normal": normal,
    }
    model = mujoco.MjModel.from_xml_path(str(result.mjcf_path))
    assert len(mat.findall("layer")) == len(expected)
    for layer in mat.findall("layer"):
        role = layer.get("role")
        texture = textures[layer.get("texture")]
        with Image.open(result.mjcf_path.parent / texture.get("file")) as image:
            np.testing.assert_array_equal(np.asarray(image), expected[role])
        assert texture.get("colorspace") == (
            "sRGB" if role == "rgb" else "linear"
        )
        channels = 3 if role in ("rgb", "normal") else 1
        assert texture.get("nchannel") == str(channels)
        role_id = getattr(mujoco.mjtTextureRole, f"mjTEXROLE_{role.upper()}")
        tex_id = model.mat_texid[0, role_id]
        assert tex_id >= 0
        assert model.tex_nchannel[tex_id] == channels
    assert len(result.diagnostics) == 1
    assert "normalTexture orientation" in result.diagnostics[0].message


@pytest.mark.parametrize("tangents", [False, True])
def test_normal_map_warns_with_or_without_authored_tangents(tmp_path, tangents):
    source = write_asset(
        tmp_path,
        trimesh.visual.material.PBRMaterial(
            normalTexture=Image.new("RGB", (2, 2), (128, 128, 255))
        ),
    )
    if tangents:
        mesh = trimesh.load_mesh(tmp_path / "mesh.glb", process=False)
        mesh.vertex_attributes["_TANGENT"] = np.tile(
            [1.0, 0.0, 0.0, 1.0], (len(mesh.vertices), 1)
        )
        mesh.export(tmp_path / "mesh.glb")

        def rename_attribute(header):
            attributes = header["meshes"][0]["primitives"][0]["attributes"]
            attributes["TANGENT"] = attributes.pop("_TANGENT")

        edit_glb(tmp_path / "mesh.glb", rename_attribute)
    result = convert(source, tmp_path / "out")
    warnings = [
        d
        for d in result.diagnostics
        if "normalTexture orientation" in d.message
    ]
    assert len(warnings) == 1
    assert warnings[0].code == "material_approximation"
    assert "even without authored tangents" in warnings[0].message
    assert (
        ET.parse(result.mjcf_path).find('.//layer[@role="normal"]') is not None
    )


def test_clearcoat_is_named_as_unsupported_without_changing_core_factors(
    tmp_path,
):
    source = write_asset(
        tmp_path,
        trimesh.visual.material.PBRMaterial(
            metallicFactor=0.3, roughnessFactor=0.6
        ),
    )
    edit_glb(
        tmp_path / "mesh.glb",
        lambda header: header["materials"][0].update(
            extensions={"KHR_materials_clearcoat": {"clearcoatFactor": 0.35}}
        ),
    )
    result = convert(source, tmp_path / "out")
    assert any(
        "Unsupported" in d.message and "KHR_materials_clearcoat" in d.message
        for d in result.diagnostics
    )
    model = mujoco.MjModel.from_xml_path(str(result.mjcf_path))
    np.testing.assert_allclose(model.mat_metallic, [0.3])
    np.testing.assert_allclose(model.mat_roughness, [0.6])


def test_same_color_different_pbr_materials_do_not_merge(tmp_path):
    scene = trimesh.Scene()
    for index, metallic in enumerate((0.0, 1.0, 0.0)):
        mesh = trimesh.creation.box()
        mesh.visual = trimesh.visual.TextureVisuals(
            material=trimesh.visual.material.PBRMaterial(
                baseColorFactor=[255, 255, 255, 255],
                metallicFactor=metallic,
                roughnessFactor=0.4,
            )
        )
        scene.add_geometry(mesh, node_name=f"part_{index}")
    source = write_asset(tmp_path, trimesh.visual.material.PBRMaterial())
    scene.export(tmp_path / "mesh.glb")
    result = convert(source, tmp_path / "out")
    model = mujoco.MjModel.from_xml_path(str(result.mjcf_path))
    assert model.nmat == 2
    np.testing.assert_allclose(model.mat_metallic[model.geom_matid], [0, 1, 0])


@pytest.mark.parametrize(
    "role", ["metallicRoughnessTexture", "normalTexture", "occlusionTexture"]
)
def test_non_color_texture_requires_uv(tmp_path, role):
    source = write_asset(
        tmp_path,
        trimesh.visual.material.PBRMaterial(
            **{role: Image.new("RGB", (2, 2), "white")}
        ),
        uv=False,
    )
    with pytest.raises(ConversionError, match="UV coordinates"):
        convert(source, tmp_path / "out")


@pytest.mark.parametrize(
    "role",
    [
        "baseColorTexture",
        "metallicRoughnessTexture",
        "normalTexture",
        "occlusionTexture",
    ],
)
@pytest.mark.parametrize(
    "setting",
    [
        {"texCoord": 1},
        {"extensions": {"KHR_texture_transform": {"offset": [0.2, 0.3]}}},
    ],
)
def test_all_pbr_texture_uv_restrictions(tmp_path, role, setting):
    source = write_asset(
        tmp_path,
        trimesh.visual.material.PBRMaterial(
            **{role: Image.new("RGB", (2, 2), "white")}
        ),
    )

    def edit(header):
        material = header["materials"][0]
        owner = (
            material["pbrMetallicRoughness"]
            if role in ("baseColorTexture", "metallicRoughnessTexture")
            else material
        )
        owner[role].update(setting)

    edit_glb(tmp_path / "mesh.glb", edit)
    with pytest.raises(ConversionError, match="UV coordinates or transforms"):
        convert(source, tmp_path / "out")


@pytest.mark.parametrize(
    "role,parameter",
    [("normalTexture", "scale"), ("occlusionTexture", "strength")],
)
def test_unsupported_texture_strength_is_not_silent(tmp_path, role, parameter):
    source = write_asset(
        tmp_path,
        trimesh.visual.material.PBRMaterial(
            **{role: Image.new("RGB", (2, 2), "white")}
        ),
    )
    edit_glb(
        tmp_path / "mesh.glb",
        lambda header: header["materials"][0][role].update({parameter: 0.5}),
    )
    with pytest.raises(ConversionError, match=f"{role}.{parameter}"):
        convert(source, tmp_path / "out")


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan")])
def test_invalid_pbr_factor_is_rejected(tmp_path, value):
    source = write_asset(
        tmp_path, trimesh.visual.material.PBRMaterial(metallicFactor=1)
    )
    edit_glb(
        tmp_path / "mesh.glb",
        lambda header: header["materials"][0]["pbrMetallicRoughness"].update(
            metallicFactor=value
        ),
    )
    with pytest.raises(ConversionError, match="metallicFactor"):
        convert(source, tmp_path / "out")


def test_explicit_urdf_material_still_overrides_pbr(tmp_path):
    source = write_asset(
        tmp_path,
        trimesh.visual.material.PBRMaterial(
            metallicFactor=0.8, roughnessFactor=0.2
        ),
    )
    root = ET.parse(source)
    material = ET.SubElement(
        root.find(".//visual"), "material", name="override"
    )
    ET.SubElement(material, "color", rgba="0 1 0 1")
    root.write(source)
    result = convert(source, tmp_path / "out")
    model = mujoco.MjModel.from_xml_path(str(result.mjcf_path))
    np.testing.assert_allclose(model.mat_rgba, [[0, 1, 0, 1]])
    np.testing.assert_allclose(model.mat_metallic, [-1])
    np.testing.assert_allclose(model.mat_roughness, [-1])


def test_partial_material_features_are_reported(tmp_path):
    source = write_asset(
        tmp_path,
        trimesh.visual.material.PBRMaterial(
            emissiveFactor=[1, 0, 0], alphaMode="MASK", doubleSided=True
        ),
    )
    result = convert(source, tmp_path / "out")
    warning = next(
        d for d in result.diagnostics if d.code == "material_approximation"
    )
    assert "emission" in warning.message
    assert "MASK" in warning.message
    assert "double-sided" in warning.message


@pytest.mark.parametrize(
    "role", ["metallicRoughnessTexture", "normalTexture", "occlusionTexture"]
)
def test_missing_pbr_image_is_not_silently_dropped(tmp_path, role):
    source = write_asset(
        tmp_path,
        trimesh.visual.material.PBRMaterial(
            **{role: Image.new("RGB", (2, 2), "white")}
        ),
    )
    edit_glb(
        tmp_path / "mesh.glb",
        lambda header: header["textures"][0].update(source=99),
    )
    with pytest.raises(ConversionError, match="cannot decode material image"):
        convert(source, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_corrupt_pbr_image_preserves_previous_output(tmp_path):
    source = write_asset(
        tmp_path,
        trimesh.visual.material.PBRMaterial(
            metallicRoughnessTexture=Image.new("RGB", (2, 2), "white")
        ),
    )
    result = convert(source, tmp_path / "out")
    before = result.mjcf_path.read_bytes()
    edit_glb(
        tmp_path / "mesh.glb",
        lambda header: header["images"][0].update(
            uri="data:image/png;base64,bm90LWFuLWltYWdl"
        ),
    )
    with pytest.raises(ConversionError, match="cannot decode material image"):
        convert(source, tmp_path / "out")
    assert result.mjcf_path.read_bytes() == before


def test_pbr_does_not_change_geometry_or_dynamics(tmp_path):
    from urdf_mujoco_converter._validation import preserve_source

    source = write_asset(
        tmp_path,
        trimesh.visual.material.PBRMaterial(
            metallicFactor=0.8, roughnessFactor=0.2
        ),
    )
    root = ET.parse(source)
    link = root.find("link")
    inertia = ET.SubElement(link, "inertial")
    ET.SubElement(inertia, "mass", value="1")
    ET.SubElement(
        inertia,
        "inertia",
        ixx="0.2",
        iyy="0.3",
        izz="0.4",
        ixy="0",
        ixz="0",
        iyz="0",
    )
    collision = ET.SubElement(link, "collision")
    ET.SubElement(ET.SubElement(collision, "geometry"), "box", size="1 1 1")
    ET.SubElement(root.getroot(), "link", name="mount")
    joint = ET.SubElement(
        root.getroot(), "joint", name="hinge", type="continuous"
    )
    ET.SubElement(joint, "parent", link="mount")
    ET.SubElement(joint, "child", link="base")
    root.write(source)
    pbr = convert(source, tmp_path / "pbr")
    material = ET.SubElement(root.find(".//visual"), "material", name="basic")
    ET.SubElement(material, "color", rgba="1 1 1 1")
    root.write(source)
    basic = convert(source, tmp_path / "basic")
    pbr_model = mujoco.MjModel.from_xml_path(str(pbr.mjcf_path))
    basic_model = mujoco.MjModel.from_xml_path(str(basic.mjcf_path))
    preserve_source(basic_model, pbr_model)
    for field in (
        "geom_contype",
        "geom_conaffinity",
        "geom_friction",
        "geom_solref",
        "geom_solimp",
    ):
        np.testing.assert_array_equal(
            getattr(pbr_model, field), getattr(basic_model, field)
        )
    pbr_mesh = next(pbr.mjcf_path.parent.glob("meshes/*.obj"))
    basic_mesh = next(basic.mjcf_path.parent.glob("meshes/*.obj"))
    assert pbr_mesh.read_bytes() == basic_mesh.read_bytes()
    trajectories = []
    for model in (pbr_model, basic_model):
        data = mujoco.MjData(model)
        data.qpos[0], data.qvel[0] = 0.3, 0.7
        mujoco.mj_step(model, data, nstep=100)
        trajectories.append(np.concatenate((data.qpos, data.qvel)))
    np.testing.assert_array_equal(*trajectories)


def test_pbr_texture_deduplication_preserves_colorspace_and_factors(tmp_path):
    """Equal PBR textures share PNG storage while distinct factors stay separate."""
    albedo = Image.new("RGB", (4, 4), (128, 128, 128))
    normal = Image.new("RGB", (4, 4), (128, 128, 128))
    scene = trimesh.Scene()
    for index, metallic in enumerate((0.2, 0.8)):
        mesh = trimesh.creation.box()
        mesh.visual = trimesh.visual.TextureVisuals(
            uv=np.zeros((len(mesh.vertices), 2)),
            material=trimesh.visual.material.PBRMaterial(
                metallicFactor=metallic,
                roughnessFactor=0.5,
                baseColorTexture=albedo,
                normalTexture=normal,
            ),
        )
        transform = np.eye(4)
        transform[:3, 3] = [index * 2, 0, 0]
        scene.add_geometry(mesh, node_name=f"part_{index}", transform=transform)
    scene.export(tmp_path / "dedup.glb")
    source = tmp_path / "robot.urdf"
    source.write_text(
        '<robot name="pbr_dedup"><link name="base"><visual><geometry>'
        '<mesh filename="dedup.glb"/></geometry></visual></link></robot>'
    )
    result = convert(source, tmp_path / "out")
    tree = ET.parse(result.mjcf_path)
    textures = tree.findall("asset/texture")
    materials = tree.findall("asset/material")
    # Same pixel bytes used for sRGB rgb and linear normal must stay distinct,
    # while both meshes reuse those two textures rather than writing four.
    assert len(textures) == 2
    assert {t.get("colorspace") for t in textures} == {"sRGB", "linear"}
    assert len(materials) == 2
    assert materials[0].get("metallic") != materials[1].get("metallic")

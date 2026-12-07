"""Prepare PBR fixtures, then render them in a separate Filament environment.

Run prepare with the converter environment and render with MuJoCo 4.1.0.
See docs/conversion.md for commands and the limits of this smoke check.
"""

import argparse
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image


def prepare(output: Path) -> None:
    """Create deterministic scalar and textured GLB fixtures and convert them."""
    import trimesh

    from urdf_mujoco_converter import convert

    output.mkdir(parents=True, exist_ok=False)
    scene = trimesh.Scene()
    variants = [(0.0, 0.15), (1.0, 0.15), (0.0, 0.8), (1.0, 0.8), (1.0, 1.0)]
    for index, (metallic, roughness) in enumerate(variants):
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=0.45)
        mesh.unmerge_vertices()
        mesh.vertex_normals = trimesh.util.unitize(mesh.vertices)
        normals = mesh.vertex_normals
        uv = np.column_stack(
            (
                np.arctan2(normals[:, 1], normals[:, 0]) / (2 * np.pi) + 0.5,
                np.arcsin(normals[:, 2]) / np.pi + 0.5,
            )
        )
        # Keep each triangle continuous across the longitude seam.
        for face in mesh.faces:
            if np.ptp(uv[face, 0]) > 0.5:
                uv[face, 0] += uv[face, 0] < 0.5
        material = trimesh.visual.material.PBRMaterial(
            baseColorFactor=[220, 160, 85, 255],
            metallicFactor=metallic,
            roughnessFactor=roughness,
        )
        if index == 4:
            packed = np.zeros((32, 32, 3), dtype=np.uint8)
            packed[:, :, 0] = 255
            packed[:16, :, 1] = 40
            packed[16:, :, 1] = 200
            packed[:, :16, 2] = 255
            material.metallicRoughnessTexture = Image.fromarray(packed)
            material.normalTexture = Image.new("RGB", (32, 32), (128, 180, 244))
            material.occlusionTexture = Image.new(
                "RGB", (32, 32), (180, 255, 255)
            )
            material.baseColorTexture = Image.new(
                "RGB", (32, 32), (220, 220, 220)
            )
        mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
        transform = np.eye(4)
        transform[:3, 3] = [(index - 2) * 1.1, 0, 0]
        scene.add_geometry(
            mesh, node_name=f"sample_{index}", transform=transform
        )
    scene.export(output / "sample.glb")
    source = output / "sample.urdf"
    source.write_text(
        '<robot name="pbr_check"><link name="base"><visual><geometry>'
        '<mesh filename="sample.glb"/></geometry></visual></link></robot>'
    )
    result = convert(source, output / "converted")
    root = ET.parse(result.mjcf_path)
    world = root.find("worldbody")
    ET.SubElement(
        world,
        "camera",
        name="preview",
        pos="0 -7 3",
        xyaxes="1 0 0 0 0.3939193 0.9191450",
        fovy="18",
    )
    ET.SubElement(
        world,
        "light",
        pos="-3 -4 5",
        dir="0.4 0.5 -1",
        directional="true",
        intensity="80000",
    )
    ET.SubElement(
        world,
        "light",
        pos="3 0 3",
        dir="-1 -0.2 -1",
        directional="true",
        intensity="20000",
    )
    ET.SubElement(
        root.find("asset"),
        "texture",
        name="preview_environment",
        type="skybox",
        builtin="gradient",
        rgb1="0.6 0.7 0.8",
        rgb2="0.1 0.1 0.1",
        width="128",
        height="768",
    )
    ET.SubElement(
        world,
        "light",
        type="image",
        texture="preview_environment",
        intensity="30000",
    )
    root.write(result.mjcf_path.parent / "preview.xml")
    metadata = {
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
        ).strip(),
        "working_tree": "uncommitted changes may be present; retain git diff with results",
        "converter_mujoco": mujoco.__version__,
        "trimesh": trimesh.__version__,
        "seed": None,
        "randomness": "none",
        "checkpoint": None,
        "left_to_right_metallic_roughness": variants,
        "last_sample": "base color, packed MR, normal and occlusion textures",
        "scene": "converted/preview.xml",
    }
    (output / "fixture.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(result.mjcf_path.parent / "preview.xml")


def render(xml: Path, output: Path) -> None:
    """Render controlled ablations and assert that PBR properties affect pixels."""
    from mujoco import mjrf
    from mujoco.rendering.filament import model_scene, renderer

    output.mkdir(parents=True, exist_ok=False)
    context = mjrf.Context(mjrf.ContextConfig())
    images = {}
    for variant in (
        "pbr",
        "no_metallic",
        "rough",
        "no_mr_maps",
        "no_normal",
        "no_occlusion",
    ):
        model = mujoco.MjModel.from_xml_path(str(xml.resolve()))
        if variant == "no_metallic":
            model.mat_metallic[:] = 0
        elif variant == "rough":
            model.mat_roughness[:] = 1
        roles = {
            "no_mr_maps": ("ROUGHNESS", "METALLIC"),
            "no_normal": ("NORMAL",),
            "no_occlusion": ("OCCLUSION",),
        }
        for role in roles.get(variant, ()):
            model.mat_texid[
                :, getattr(mujoco.mjtTextureRole, f"mjTEXROLE_{role}")
            ] = -1
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        render = renderer.Renderer(context)
        scene = model_scene.ModelScene(context, model, render.scene("preview"))
        pixels = np.zeros((400, 1200, 3), dtype=np.uint8)
        render.target("output", pixels)
        scene.update(data)
        camera = mujoco.MjvCamera()
        camera.type = int(mujoco.mjtCamera.mjCAMERA_FIXED)
        camera.fixedcamid = model.camera("preview").id
        view = renderer.View(
            scene="preview",
            target="output",
            camera=mujoco.mjv_camera2GLCamera(model, data, camera),
        )
        render.render([view])
        Image.fromarray(pixels).save(output / f"{variant}.png")
        images[variant] = pixels.copy()
        # Destroy scene resources before the context or its underlying model.
        del scene, render
    metrics = {}
    for variant, pixels in images.items():
        if variant == "pbr":
            continue
        delta = np.abs(images["pbr"].astype(float) - pixels.astype(float))
        metrics[variant] = {
            "mean_absolute_difference": float(delta.mean()),
            "changed_pixels": int(np.count_nonzero(np.max(delta, axis=2) > 2)),
        }
    report = {
        "mujoco": mujoco.__version__,
        "scene": str(xml.resolve()),
        "resolution": [1200, 400],
        "metrics": metrics,
        "scope": "Pixel sensitivity smoke check; not source-GLB appearance equivalence or authored-tangent validation",
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if any(value["changed_pixels"] < 100 for value in metrics.values()):
        raise RuntimeError(
            "A PBR ablation did not change at least 100 pixels; inspect renders"
        )


def main() -> None:
    """Select fixture generation or independent Filament rendering."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("output", type=Path)
    render_parser = commands.add_parser("render")
    render_parser.add_argument("xml", type=Path)
    render_parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.output)
    else:
        render(args.xml, args.output)


if __name__ == "__main__":
    main()

"""Resolve local resources and export portable, single-shape OBJ assets."""

import json
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from ._common import ConversionError, Diagnostic, fmt, notice, numbers


class MeshExporter:
    """Own mesh/material deduplication and file names for one conversion."""

    def __init__(
        self,
        source: Path,
        stage: Path,
        output: Path,
        packages: dict[str, Path],
        asset: ET.Element,
        diagnostics: list[Diagnostic],
        allow_hull: bool,
    ) -> None:
        self.source = source
        self.stage = stage
        self.output = output
        self.packages = packages
        self.asset = asset
        self.diagnostics = diagnostics
        self.allow_hull = allow_hull
        self.cache: dict[tuple, list[dict[str, str]]] = {}
        self.materials: dict[tuple, str] = {}
        self.texture_count = 0
        self.mesh_count = 0

    def resolve(self, reference: str, *, base: Path | None = None) -> Path:
        """Resolve a local path or explicitly mapped package URI."""
        if reference.startswith("package://"):
            package, separator, relative = reference[10:].partition("/")
            if not separator or package not in self.packages:
                raise ConversionError(f"Unmapped package URI: {reference}")
            root = self.packages[package].resolve()
            path = (root / relative).resolve()
            if not path.is_relative_to(root):
                raise ConversionError(
                    f"Package resource escapes its root: {reference}"
                )
        elif "://" in reference:
            raise ConversionError(
                f"Only local paths and package:// URIs are supported: {reference}"
            )
        else:
            path = ((base or self.source.parent) / reference).resolve()
        if not reference or not path.is_file():
            raise ConversionError(f"Missing resource: {reference!r} ({path})")
        if path.is_relative_to(self.output):
            raise ConversionError(
                f"Output directory contains an input resource: {path}"
            )
        return path

    def material(
        self, rgba: np.ndarray, image: Image.Image | None = None
    ) -> str:
        """Write basic color and optional PNG texture as an MJCF material."""
        if (
            rgba.shape != (4,)
            or not np.isfinite(rgba).all()
            or (rgba < 0).any()
            or (rgba > 1).any()
        ):
            raise ConversionError(
                "Material RGBA must contain four values in [0, 1]"
            )
        # Color-only materials are common and inexpensive to reuse.
        key = tuple(rgba) if image is None else None
        if key is not None and key in self.materials:
            return self.materials[key]
        name = f"material_{len(self.asset.findall('material')):04d}"
        attributes = {"name": name, "rgba": fmt(rgba)}
        if image is not None:
            texture = f"texture_{self.texture_count:04d}"
            self.texture_count += 1
            folder = self.stage / "textures"
            folder.mkdir(exist_ok=True)
            image.convert("RGBA").save(folder / f"{texture}.png")
            ET.SubElement(
                self.asset,
                "texture",
                name=texture,
                type="2d",
                file=f"textures/{texture}.png",
            )
            attributes["texture"] = texture
        ET.SubElement(self.asset, "material", attributes)
        if key is not None:
            self.materials[key] = name
        return name

    def urdf_material(self, material: ET.Element) -> str:
        """Convert an explicit URDF color/texture material."""
        color, texture = material.find("color"), material.find("texture")
        rgba = numbers(
            "1 1 1 1" if color is None else color.get("rgba"),
            4,
            "material.rgba",
        )
        image = None
        if texture is not None:
            with Image.open(
                self.resolve(texture.get("filename", ""))
            ) as loaded:
                image = loaded.copy()
        return self.material(rgba, image)

    def export(
        self,
        mesh_node: ET.Element,
        collision: bool,
        *,
        use_materials: bool = True,
    ) -> list[dict[str, str]]:
        """Export each scene/material part with baked scene transforms and scale."""
        path = self.resolve(mesh_node.get("filename", ""))
        scale = numbers(
            mesh_node.get("scale", "1 1 1"), 3, f"{path}: mesh scale"
        )
        if (scale == 0).any():
            raise ConversionError(f"{path}: mesh scale must be nonzero")
        key = (path, tuple(scale), collision, use_materials)
        if key in self.cache:
            return self.cache[key]
        if path.suffix.lower() not in {".obj", ".stl", ".glb"}:
            raise ConversionError(
                f"{path}: supported mesh formats are OBJ, STL and GLB"
            )
        if path.suffix.lower() == ".glb":
            self._check_glb(path)
        failures = []
        exporter = self

        class LocalResolver(trimesh.resolvers.FilePathResolver):
            """Prevent trimesh's optional-material fallback from hiding missing files."""

            def get(self, name: str) -> bytes:
                """Read a declared resource without searching alternate basenames."""
                try:
                    resource = exporter.resolve(name, base=Path(self.parent))
                    if resource.suffix.lower() != ".mtl":
                        with Image.open(resource) as image:
                            image.verify()
                    return resource.read_bytes()
                except (ConversionError, OSError, ValueError) as exc:
                    failures.append(str(exc))
                    raise

            def namespaced(self, namespace: str) -> "LocalResolver":
                """Keep the strict resolver for material subdirectories."""
                return LocalResolver(Path(self.parent) / namespace)

        try:
            scene = trimesh.load_scene(
                path, process=False, resolver=LocalResolver(path)
            )
        except Exception as exc:
            raise ConversionError(f"Cannot load mesh {path}: {exc}") from exc
        if failures:
            raise ConversionError(
                f"{path}: cannot load material resources: {'; '.join(failures)}"
            )
        result = []
        for node_name in sorted(scene.graph.nodes_geometry):
            transform, geometry_name = scene.graph[node_name]
            mesh = scene.geometry[geometry_name].copy()
            if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
                raise ConversionError(
                    f"{path}: expected nonempty triangle geometry"
                )
            matrix = np.diag([*scale, 1.0]) @ transform
            try:
                normals = mesh.vertex_normals @ np.linalg.inv(matrix[:3, :3])
            except np.linalg.LinAlgError as exc:
                raise ConversionError(
                    f"{path}: singular scene transform"
                ) from exc
            mesh.vertices = mesh.vertices @ matrix[:3, :3].T + matrix[:3, 3]
            if np.linalg.det(matrix[:3, :3]) < 0:
                mesh.faces = mesh.faces[:, ::-1]
            mesh.vertex_normals = trimesh.util.unitize(normals)
            if (
                not np.isfinite(mesh.vertices).all()
                or (mesh.area_faces <= 0).any()
            ):
                raise ConversionError(
                    f"{path}: nonfinite or degenerate triangle geometry"
                )
            for part in self._parts(mesh):
                if collision:
                    # STL repeats vertices; topology checks need a welded copy.
                    checked = trimesh.Trimesh(
                        part.vertices, part.faces, process=True
                    )
                    if not checked.is_watertight or not checked.is_convex:
                        if not self.allow_hull:
                            raise ConversionError(
                                f"{path}: collision must be a closed convex solid; explicitly enable allow_convex_hull to approximate"
                            )
                        try:
                            part = checked.convex_hull
                        except Exception as exc:
                            raise ConversionError(
                                f"{path}: cannot construct a 3D convex hull: {exc}"
                            ) from exc
                        notice(
                            self.diagnostics,
                            "collision_convex_hull",
                            "Replaced collision geometry with its convex hull",
                            str(path),
                        )
                material = (
                    self._mesh_material(part, path)
                    if not collision and use_materials
                    else None
                )
                if not collision and len(part.vertices) < 4:
                    part = self._subdivide_triangle(part)
                    notice(
                        self.diagnostics,
                        "visual_triangle_subdivision",
                        "Subdivided a visual triangle without changing its surface or UV mapping (MuJoCo requires at least four vertices)",
                        str(path),
                        level="info",
                    )
                name = f"mesh_{self.mesh_count:04d}"
                self.mesh_count += 1
                folder = self.stage / "meshes"
                folder.mkdir(exist_ok=True)
                self._write_obj(part, folder / f"{name}.obj")
                ET.SubElement(
                    self.asset,
                    "mesh",
                    name=name,
                    file=f"meshes/{name}.obj",
                    inertia="convex" if collision else "shell",
                )
                attributes = {"type": "mesh", "mesh": name}
                if material is not None:
                    attributes["material"] = material
                result.append(attributes)
        if not result:
            raise ConversionError(f"{path}: no mesh instances found")
        self.cache[key] = result
        return result

    @staticmethod
    def _subdivide_triangle(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
        attributes = {"normals": mesh.vertex_normals}
        uv = getattr(mesh.visual, "uv", None)
        if uv is not None:
            attributes["uv"] = uv
        vertices, faces, interpolated = trimesh.remesh.subdivide(
            mesh.vertices, mesh.faces, vertex_attributes=attributes
        )
        visual = mesh.visual.copy() if uv is not None else None
        if visual is not None:
            visual.uv = interpolated["uv"]
        return trimesh.Trimesh(
            vertices,
            faces,
            vertex_normals=trimesh.util.unitize(interpolated["normals"]),
            visual=visual,
            process=False,
        )

    def _check_glb(self, path: Path) -> None:
        with path.open("rb") as stream:
            header = stream.read(20)
            if len(header) != 20:
                raise ConversionError(f"{path}: invalid GLB header")
            magic, version, _, length, kind = struct.unpack("<4sIIII", header)
            if magic != b"glTF" or version != 2 or kind != 0x4E4F534A:
                raise ConversionError(f"{path}: expected GLB 2.0")
            try:
                document = json.loads(stream.read(length))
            except (ValueError, UnicodeError) as exc:
                raise ConversionError(f"{path}: invalid GLB JSON") from exc
        if (
            document.get("skins")
            or document.get("animations")
            or any(
                primitive.get("targets")
                for mesh in document.get("meshes", [])
                for primitive in mesh.get("primitives", [])
            )
        ):
            raise ConversionError(
                f"{path}: skinned, animated and morph-target GLB assets are unsupported"
            )
        if document.get("extensionsRequired"):
            raise ConversionError(
                f"{path}: required GLB extensions are unsupported: {document['extensionsRequired']}"
            )
        for material in document.get("materials", []):
            texture = material.get("pbrMetallicRoughness", {}).get(
                "baseColorTexture", {}
            )
            if texture.get("texCoord", 0) != 0 or texture.get("extensions"):
                raise ConversionError(
                    f"{path}: base color texture requires unsupported UV coordinates or transforms"
                )
        if any(
            item.get("uri") and not item["uri"].startswith("data:")
            for group in ("buffers", "images")
            for item in document.get(group, [])
        ):
            raise ConversionError(
                f"{path}: GLB must embed its buffers and images"
            )

    def _parts(self, mesh: trimesh.Trimesh) -> list[trimesh.Trimesh]:
        visual = mesh.visual
        if visual.kind != "texture" or not isinstance(
            visual.material, trimesh.visual.material.MultiMaterial
        ):
            return [mesh]
        assignments = visual.face_materials
        if assignments is None:
            raise ConversionError(
                "Mesh has multiple materials without face assignments"
            )
        parts = []
        for index in np.unique(assignments):
            part = mesh.submesh(
                [np.flatnonzero(assignments == index)], append=True
            )
            part.visual.material = visual.material.materials[index]
            parts.append(part)
        return parts

    def _mesh_material(self, mesh: trimesh.Trimesh, path: Path) -> str | None:
        visual = mesh.visual
        if visual.kind in {"vertex", "face"}:
            colors = (
                visual.vertex_colors
                if visual.kind == "vertex"
                else visual.face_colors
            )
            if not np.all(colors == colors[0]):
                raise ConversionError(
                    f"{path}: varying vertex/face colors require a baked base-color texture"
                )
            return self.material(np.asarray(colors[0], dtype=float) / 255)
        if visual.kind != "texture":
            return None
        material = visual.material
        if isinstance(material, trimesh.visual.material.PBRMaterial):
            rgba = material.baseColorFactor
            rgba = (
                np.ones(4)
                if rgba is None
                else np.asarray(rgba, dtype=float) / 255
            )
            image = material.baseColorTexture
            notice(
                self.diagnostics,
                "material_approximation",
                "Preserved base color/texture; MJCF does not reproduce the full GLTF PBR material",
                str(path),
            )
        else:
            rgba = np.asarray(material.diffuse, dtype=float) / 255
            image = material.image
        if image is not None and (
            visual.uv is None or len(visual.uv) != len(mesh.vertices)
        ):
            raise ConversionError(
                f"{path}: textured mesh requires UV coordinates"
            )
        return self.material(rgba, image)

    @staticmethod
    def _write_obj(mesh: trimesh.Trimesh, path: Path) -> None:
        uv = getattr(mesh.visual, "uv", None)
        normals = mesh.vertex_normals
        with path.open("w", encoding="utf-8") as stream:
            stream.write("o mesh\n")
            for vertex in mesh.vertices:
                stream.write(f"v {fmt(vertex)}\n")
            if uv is not None:
                for coordinate in uv:
                    stream.write(f"vt {fmt(coordinate)}\n")
            for normal in normals:
                stream.write(f"vn {fmt(normal)}\n")
            for face in mesh.faces + 1:
                indices = [
                    f"{i}/{i}/{i}" if uv is not None else f"{i}//{i}"
                    for i in face
                ]
                stream.write(f"f {' '.join(indices)}\n")

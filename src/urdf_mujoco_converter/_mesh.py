"""Resolve local resources and export portable, single-shape OBJ assets."""

import base64
import binascii
import hashlib
import io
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
        self.textures: dict[tuple, str] = {}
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
        self,
        rgba: np.ndarray,
        image: Image.Image | None = None,
        *,
        metallic: float | None = None,
        roughness: float | None = None,
        layers: dict[str, Image.Image] | None = None,
    ) -> str:
        """Write a basic or metallic-roughness material with portable textures."""
        if (
            rgba.shape != (4,)
            or not np.isfinite(rgba).all()
            or (rgba < 0).any()
            or (rgba > 1).any()
        ):
            raise ConversionError(
                "Material RGBA must contain four values in [0, 1]"
            )
        factors = {"metallic": metallic, "roughness": roughness}
        for role, value in factors.items():
            if value is not None and (
                not np.isfinite(value) or not 0 <= value <= 1
            ):
                raise ConversionError(f"Material {role} must be in [0, 1]")
        if image is not None and layers:
            raise ConversionError("Material cannot mix texture and layers")
        legacy_texture = (
            # Preserve the legacy RGBA PNG / RGB sampling contract for URDF/MTL.
            self._texture(image.convert("RGBA"), "auto", nchannel=3)
            if image is not None
            else None
        )
        textures = {
            role: self._texture(layer, "sRGB" if role == "rgb" else "linear")
            for role, layer in (layers or {}).items()
        }
        # Include PBR factors and resolved texture identities so materials stay
        # distinct whenever color, metallic/roughness, or image roles differ.
        key = (
            tuple(rgba),
            metallic,
            roughness,
            legacy_texture,
            tuple(sorted(textures.items())),
        )
        if key in self.materials:
            return self.materials[key]
        name = f"material_{len(self.asset.findall('material')):04d}"
        attributes = {"name": name, "rgba": fmt(rgba)}
        attributes.update(
            {
                role: fmt([value])
                for role, value in factors.items()
                if value is not None
            }
        )
        if legacy_texture is not None:
            attributes["texture"] = legacy_texture
        node = ET.SubElement(self.asset, "material", attributes)
        for role, texture in textures.items():
            ET.SubElement(node, "layer", role=role, texture=texture)
        self.materials[key] = name
        return name

    def _texture(
        self,
        image: Image.Image,
        colorspace: str,
        *,
        nchannel: int | None = None,
    ) -> str:
        """Save a PNG with explicit channel count and color interpretation."""
        channels = nchannel if nchannel is not None else len(image.getbands())
        texture_key = (
            image.mode,
            image.size,
            colorspace,
            channels,
            hashlib.sha256(image.tobytes()).digest(),
        )
        existing = self.textures.get(texture_key)
        if existing is not None:
            return existing
        name = f"texture_{self.texture_count:04d}"
        self.texture_count += 1
        folder = self.stage / "textures"
        folder.mkdir(exist_ok=True)
        image.save(folder / f"{name}.png")
        ET.SubElement(
            self.asset,
            "texture",
            name=name,
            type="2d",
            file=f"textures/{name}.png",
            nchannel=str(channels),
            colorspace=colorspace,
        )
        self.textures[texture_key] = name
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
            mesh = scene.geometry[geometry_name]
            if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
                raise ConversionError(
                    f"{path}: expected nonempty triangle geometry"
                )
            # Imported vertex normals live in trimesh's cache. A default copy
            # discards them and subsequently recomputes different smooth normals.
            mesh = mesh.copy(include_cache=True)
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
            chunk = stream.read(8)
            binary = b""
            if len(chunk) == 8:
                size, kind = struct.unpack("<II", chunk)
                if kind == 0x004E4942:
                    binary = stream.read(size)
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
        images = set()
        for material in document.get("materials", []):
            pbr = material.get("pbrMetallicRoughness", {})
            for role in ("metallicFactor", "roughnessFactor"):
                value = pbr.get(role, 1.0)
                if (
                    not isinstance(value, (int, float))
                    or not np.isfinite(value)
                    or not 0 <= value <= 1
                ):
                    raise ConversionError(f"{path}: {role} must be in [0, 1]")
            for role, texture in {**material, **pbr}.items():
                if not role.endswith("Texture") or not isinstance(
                    texture, dict
                ):
                    continue
                if texture.get("texCoord", 0) != 0 or texture.get("extensions"):
                    raise ConversionError(
                        f"{path}: {role} requires unsupported UV coordinates or transforms"
                    )
                for parameter in ("scale", "strength"):
                    if texture.get(parameter, 1.0) != 1.0:
                        raise ConversionError(
                            f"{path}: {role}.{parameter} other than 1 is unsupported"
                        )
                try:
                    index = texture["index"]
                    if not isinstance(index, int) or index < 0:
                        raise ValueError("invalid texture index")
                    image_index = document["textures"][index]["source"]
                    if not isinstance(image_index, int) or image_index < 0:
                        raise ValueError("invalid image index")
                    images.add(image_index)
                except (KeyError, IndexError, TypeError, ValueError) as exc:
                    raise ConversionError(
                        f"{path}: invalid {role} image reference"
                    ) from exc
            if material.get("extensions"):
                notice(
                    self.diagnostics,
                    "material_approximation",
                    "Unsupported GLTF material extensions are not preserved: "
                    + ", ".join(sorted(material["extensions"])),
                    str(path),
                )
        if document.get("samplers"):
            notice(
                self.diagnostics,
                "material_approximation",
                "GLTF sampler filtering/wrapping is not preserved; renderer defaults apply",
                str(path),
            )
        if any(
            "normalTexture" in material
            for material in document.get("materials", [])
        ) or any(
            "TANGENT" in primitive.get("attributes", {})
            for mesh in document.get("meshes", [])
            for primitive in mesh.get("primitives", [])
        ):
            notice(
                self.diagnostics,
                "material_approximation",
                "OBJ does not retain authored GLTF tangents; normalTexture orientation is not guaranteed even without authored tangents, because shading uses the target renderer's tangent frame",
                str(path),
            )
        if any(
            item.get("uri") and not item["uri"].startswith("data:")
            for group in ("buffers", "images")
            for item in document.get(group, [])
        ):
            raise ConversionError(
                f"{path}: GLB must embed its buffers and images"
            )
        # trimesh may silently discard images it cannot decode. Fail before loading.
        for index in images:
            try:
                image = document["images"][index]
                if "uri" in image:
                    data = self._data_uri(image["uri"])
                else:
                    view = document["bufferViews"][image["bufferView"]]
                    buffer = document["buffers"][view["buffer"]]
                    data = (
                        self._data_uri(buffer["uri"])
                        if "uri" in buffer
                        else binary
                    )
                    start = view.get("byteOffset", 0)
                    data = data[start : start + view["byteLength"]]
                with Image.open(io.BytesIO(data)) as decoded:
                    decoded.load()
            except (
                KeyError,
                IndexError,
                TypeError,
                ValueError,
                OSError,
            ) as exc:
                raise ConversionError(
                    f"{path}: cannot decode material image {index}"
                ) from exc

    @staticmethod
    def _data_uri(uri: str) -> bytes:
        """Decode an embedded GLTF image or buffer without external resolution."""
        header, separator, data = uri.partition(",")
        if (
            not separator
            or not header.startswith("data:")
            or not header.endswith(";base64")
        ):
            raise ValueError("Expected a base64 data URI")
        try:
            return base64.b64decode(data, validate=True)
        except binascii.Error as exc:
            raise ValueError("Invalid base64 data URI") from exc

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
        normals = mesh.vertex_normals
        for index in np.unique(assignments):
            faces = np.flatnonzero(assignments == index)
            # submesh remaps vertices in sorted source-index order but only
            # copies face normals. Restore the matching authored vertex normals.
            vertices = np.unique(mesh.faces[faces])
            part = mesh.submesh([faces], append=True)
            part.vertex_normals = normals[vertices]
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
            return self._pbr_material(mesh, path)
        rgba = np.asarray(material.diffuse, dtype=float) / 255
        image = material.image
        if image is not None and (
            visual.uv is None or len(visual.uv) != len(mesh.vertices)
        ):
            raise ConversionError(
                f"{path}: textured mesh requires UV coordinates"
            )
        return self.material(rgba, image)

    def _pbr_material(self, mesh: trimesh.Trimesh, path: Path) -> str:
        """Preserve core GLTF metallic-roughness properties and texture roles."""
        material = mesh.visual.material
        rgba = (
            np.ones(4)
            if material.baseColorFactor is None
            else np.asarray(material.baseColorFactor, dtype=float) / 255
        )
        if material.alphaMode in (None, "OPAQUE"):
            rgba[3] = 1.0
        layers = {}
        if material.baseColorTexture is not None:
            layers["rgb"] = material.baseColorTexture.convert("RGB")
        if material.metallicRoughnessTexture is not None:
            packed = material.metallicRoughnessTexture.convert("RGB")
            layers["roughness"] = packed.getchannel("G")
            layers["metallic"] = packed.getchannel("B")
        if material.occlusionTexture is not None:
            layers["occlusion"] = material.occlusionTexture.convert(
                "RGB"
            ).getchannel("R")
        if material.normalTexture is not None:
            layers["normal"] = material.normalTexture.convert("RGB")
        if layers and (
            mesh.visual.uv is None
            or np.shape(mesh.visual.uv) != (len(mesh.vertices), 2)
            or not np.isfinite(mesh.visual.uv).all()
        ):
            raise ConversionError(
                f"{path}: textured mesh requires finite UV coordinates"
            )
        unsupported = []
        if material.emissiveTexture is not None or (
            material.emissiveFactor is not None
            and np.any(material.emissiveFactor)
        ):
            unsupported.append("emission")
        if material.alphaMode not in (None, "OPAQUE"):
            unsupported.append(f"alpha mode {material.alphaMode}")
        if material.doubleSided:
            unsupported.append("double-sided shading")
        if unsupported:
            notice(
                self.diagnostics,
                "material_approximation",
                "Preserved core PBR properties; not reproduced: "
                + ", ".join(unsupported),
                str(path),
            )
        return self.material(
            rgba,
            metallic=1.0
            if material.metallicFactor is None
            else material.metallicFactor,
            roughness=1.0
            if material.roughnessFactor is None
            else material.roughnessFactor,
            layers=layers,
        )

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

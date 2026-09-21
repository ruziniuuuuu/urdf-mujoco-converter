"""Compose native MJCF fragments without replacing the source URDF model."""

import re
import shutil
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ._common import ConversionError, notice
from ._mesh import MeshExporter


@dataclass(frozen=True)
class MjcfConfig:
    """One XML fragment with optional instance prefix and URDF body ownership.

    Args:
        path: Native MJCF fragment file. Includes/resources are relative to it.
        prefix: Prefix for local definitions and owned URDF object references.
        bodies: Unprefixed URDF link names owned by this fragment. None permits
            robot-wide configuration; a tuple limits updates and references.
    """

    path: str | Path
    prefix: str = ""
    bodies: tuple[str, ...] | None = None


# These protect URDF authority, not a whitelist of MuJoCo physics attributes.
POSE = {"pos", "quat", "euler", "axisangle", "xyaxes", "zaxis"}
PROTECTED = {
    "body": POSE | {"mocap"},
    "joint": POSE | {"type", "axis", "range", "limited", "ref"},
    "geom": POSE
    | {
        "type",
        "size",
        "fromto",
        "mesh",
        "hfield",
        "fitscale",
        "mass",
        "density",
    },
}
REFERENCES = {
    "body": "body",
    "body1": "body",
    "body2": "body",
    "target": "body",
    "joint": "joint",
    "joint1": "joint",
    "joint2": "joint",
    "jointinparent": "joint",
    "geom": "geom",
    "geom1": "geom",
    "geom2": "geom",
    "site": "site",
    "site1": "site",
    "site2": "site",
    "refsite": "site",
    "cranksite": "site",
    "slidersite": "site",
    "sidesite": "site",
    "tendon": "tendon",
    "tendon1": "tendon",
    "tendon2": "tendon",
    "actuator": "actuator",
    "camera": "camera",
    "material": "material",
    "texture": "texture",
    "mesh": "mesh",
    "hfield": "hfield",
    "class": "default",
    "childclass": "default",
    "instance": "instance",
}
GLOBALS = {"compiler", "option", "size", "visual", "statistic"}


def configurations(
    source: str | Path | MjcfConfig | Sequence | None,
) -> list[MjcfConfig]:
    """Normalize XML inputs; legacy mappings/YAML are deliberately unsupported."""
    if source is None:
        return []
    if isinstance(source, (str, Path, MjcfConfig)):
        source = [source]
    if not isinstance(source, Sequence):
        raise ConversionError("config requires XML paths or MjcfConfig entries")
    result = []
    for item in source:
        if not isinstance(item, (str, Path, MjcfConfig)):
            raise ConversionError(
                "config requires XML paths or MjcfConfig entries"
            )
        item = item if isinstance(item, MjcfConfig) else MjcfConfig(item)
        if item.prefix and not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_]*", item.prefix
        ):
            raise ConversionError(f"Invalid instance prefix: {item.prefix!r}")
        if item.bodies is not None and (
            not isinstance(item.bodies, tuple)
            or any(not isinstance(name, str) for name in item.bodies)
        ):
            raise ConversionError(
                "MjcfConfig.bodies requires a tuple of URDF link names"
            )
        result.append(item)
    return result


def _read(
    path: Path,
    exporter: MeshExporter,
    inputs: set[Path],
    origins: dict,
    stack: tuple = (),
) -> ET.Element:
    if path in stack:
        raise ConversionError(f"Cyclic XML include: {path}")
    if path.is_relative_to(exporter.output):
        raise ConversionError(f"Output contains configuration input: {path}")
    try:
        text = path.read_text(encoding="utf-8")
        if "<!DOCTYPE" in text or "<!ENTITY" in text:
            raise ConversionError(f"XML entities/DTDs are unsupported: {path}")
        root = ET.fromstring(text)
    except (OSError, ET.ParseError) as exc:
        raise ConversionError(
            f"Cannot read MJCF configuration {path}: {exc}"
        ) from exc
    if root.tag not in {"mujoco", "mujocoinclude"} or root.attrib:
        raise ConversionError(
            f"{path}: expected a plain <mujoco> or <mujocoinclude> fragment root"
        )
    inputs.add(path)
    for node in root.iter():
        origins[node] = path.parent
    for parent in list(root.iter()):
        for index, child in reversed(list(enumerate(parent))):
            if child.tag != "include":
                continue
            if set(child.attrib) != {"file"} or len(child):
                raise ConversionError(f"{path}: include requires only file")
            included = exporter.resolve(child.get("file"), base=path.parent)
            fragment = _read(
                included, exporter, inputs, origins, (*stack, path)
            )
            parent.remove(child)
            for node in reversed(list(fragment)):
                parent.insert(index, node)
    return root


def _objects(root: ET.Element) -> tuple[dict, dict]:
    objects, owners = {}, {}

    def walk(
        node: ET.Element, body: str | None = None, section: str = ""
    ) -> None:
        if node.tag == "body":
            body = node.get("name")
        kind = node.tag
        if section in {"actuator", "sensor", "tendon", "equality"}:
            kind = section
        name = node.get("class") if node.tag == "default" else node.get("name")
        if name:
            if (kind, name) in objects:
                raise ConversionError(f"Duplicate XML object: {kind} {name}")
            objects[(kind, name)] = node
            owners[(kind, name)] = body
        for child in node:
            walk(child, body, node.tag)

    walk(root)
    return objects, owners


def apply_configs(
    root: ET.Element,
    configs: list[MjcfConfig],
    exporter: MeshExporter,
    metadata: dict,
) -> None:
    """Apply scoped XML updates/additions and collect their local resources."""
    claims: set[tuple] = set()
    inputs: set[Path] = set()
    originals, body_owners = _objects(root)
    for (kind, name), node in originals.items():
        if kind == "equality":
            body_owners[(kind, name)] = body_owners.get(
                ("joint", node.get("joint1"))
            )
    created_owners: dict[tuple, int | None] = {}
    pending_references = []
    copied: dict[Path, str] = {}

    def claim(key: tuple) -> None:
        if key in claims:
            raise ConversionError(
                f"Duplicate/conflicting XML configuration: {key}"
            )
        claims.add(key)

    def attributes(
        target: ET.Element,
        patch: ET.Element,
        key: tuple,
        protected: set = frozenset(),
    ) -> None:
        for attr, value in patch.attrib.items():
            if attr == "name":
                continue
            if attr in protected:
                raise ConversionError(
                    f"{key}: {attr} belongs to the source URDF"
                )
            claim((*key, attr))
            target.set(attr, value)
            notice(
                exporter.diagnostics,
                "xml_parameter",
                f"Set {attr}={value}",
                ".".join(map(str, key)),
                level="info",
            )

    def settings(target: ET.Element, patch: ET.Element, key: tuple) -> None:
        attributes(target, patch, key)
        for child in patch:
            identity = (
                child.get("class")
                if child.tag == "default"
                else child.get("name")
            )
            if identity:
                claim((*key, child.tag, identity))
                target.append(child)
            else:
                existing = target.find(child.tag)
                if existing is None:
                    existing = ET.SubElement(target, child.tag)
                settings(existing, child, (*key, child.tag))

    for config_index, config in enumerate(configs):
        path = Path(config.path).resolve()
        origins: dict = {}
        fragment = _read(path, exporter, inputs, origins)
        allowed = (
            None
            if config.bodies is None
            else {config.prefix + name for name in config.bodies}
        )
        if allowed is not None and not allowed <= {
            name for kind, name in originals if kind == "body"
        }:
            raise ConversionError(f"{path}: scope contains unknown URDF bodies")
        remap = {}
        for (kind, name), owner in body_owners.items():
            if config.prefix and (allowed is None or owner in allowed):
                if name.startswith(config.prefix):
                    remap[(kind, name[len(config.prefix) :])] = name
                elif kind == "equality" and name.startswith(
                    "mimic_" + config.prefix
                ):
                    remap[
                        (kind, "mimic_" + name[len("mimic_" + config.prefix) :])
                    ] = name
        local, _ = _objects(fragment)
        for kind, name in local:
            remap.setdefault((kind, name), config.prefix + name)
        directories = {}
        for compiler in fragment.findall("compiler"):
            directories.update(compiler.attrib)
        for node in fragment.iter():
            if node.tag == "default":
                for child in node:
                    if (
                        child.tag in PROTECTED
                        and set(child.attrib) & PROTECTED[child.tag]
                    ):
                        raise ConversionError(
                            f"{path}: defaults cannot change URDF geometry, frames or joint limits"
                        )
            for attr, value in list(node.attrib.items()):
                if attr == "file" or (
                    node.tag == "texture" and attr.startswith("file")
                ):
                    directory = directories.get("assetdir", "")
                    directory = directories.get(
                        "texturedir" if node.tag == "texture" else "meshdir",
                        directory,
                    )
                    resource = exporter.resolve(
                        value, base=origins[node] / directory
                    )
                    if node.tag == "model":
                        raise ConversionError(
                            "Embedded models belong in the source assembly, not XML configuration"
                        )
                    inputs.add(resource)
                    if resource not in copied:
                        folder = (
                            "textures" if node.tag == "texture" else "meshes"
                        )
                        relative = f"{folder}/config_{len(copied):04d}{resource.suffix}"
                        destination = exporter.stage / relative
                        destination.parent.mkdir(exist_ok=True)
                        shutil.copyfile(resource, destination)
                        copied[resource] = relative
                    node.set(attr, copied[resource])
                elif attr in REFERENCES:
                    kind = REFERENCES[attr]
                    # Class is a definition on <default>, a reference elsewhere.
                    node.set(attr, remap.get((kind, value), value))
                elif attr in {"objname", "refname"}:
                    kind = node.get(
                        "objtype" if attr == "objname" else "reftype", ""
                    )
                    node.set(
                        attr,
                        remap.get(
                            ("body" if kind == "xbody" else kind, value), value
                        ),
                    )
        # Definitions belong to their source fragment, including nested classes.
        for kind, name in local:
            key = (kind, remap[(kind, name)])
            if key not in originals:
                created_owners[key] = None if not allowed else config_index
        # Names need their element namespace, not a global string substitution.
        for (kind, name), node in local.items():
            node.set(
                "class" if node.tag == "default" else "name",
                remap[(kind, name)],
            )
        for compiler in fragment.findall("compiler"):
            for attr in ("meshdir", "texturedir", "assetdir"):
                compiler.attrib.pop(attr, None)
            if (
                "strippath" in compiler.attrib
                and compiler.get("strippath") != "false"
            ):
                raise ConversionError(
                    "compiler.strippath would break portable resource references"
                )
        for node in fragment.iter():
            if node.tag == "inertial":
                raise ConversionError(
                    f"{path}: inertials belong to the source URDF"
                )
            if node.tag == "default":
                if (
                    allowed is not None
                    and node is fragment.find("default")
                    and not node.get("class")
                    and any(child.tag != "default" for child in node)
                ):
                    raise ConversionError(
                        f"{path}: component defaults must use named classes"
                    )
            for attr, value in node.attrib.items():
                kind = REFERENCES.get(attr)
                if attr in {"objname", "refname"}:
                    kind = node.get(
                        "objtype" if attr == "objname" else "reftype"
                    )
                    kind = "body" if kind == "xbody" else kind
                if kind and not (node.tag == "default" and attr == "class"):
                    pending_references.append(
                        (kind, value, allowed, config_index, path)
                    )

        def world(
            patch: ET.Element,
            parent: ET.Element,
            path: Path = path,
            allowed: set | None = allowed,
        ) -> None:
            for node in patch:
                if node.tag in {"body", "joint", "geom"}:
                    name = node.get("name")
                    target = originals.get((node.tag, name))
                    if target is None:
                        raise ConversionError(
                            f"{path}: unknown {node.tag} update target: {name}"
                        )
                    if (
                        allowed is not None
                        and body_owners[(node.tag, name)] not in allowed
                    ):
                        raise ConversionError(
                            f"{path}: target outside component: {name}"
                        )
                    if parent.tag == "body" and target not in list(parent):
                        raise ConversionError(
                            f"{path}: {name} does not belong directly to body {parent.get('name')}"
                        )
                    if (
                        node.tag == "body"
                        and node.get("childclass")
                        and allowed is not None
                        and any(
                            body.get("name") not in allowed
                            for body in target.iter("body")
                        )
                    ):
                        raise ConversionError(
                            f"{path}: childclass would affect another component"
                        )
                    attributes(
                        target, node, (node.tag, name), PROTECTED[node.tag]
                    )
                    if node.tag == "body":
                        world(node, target)
                    elif len(node):
                        raise ConversionError(
                            f"{path}: nested elements cannot change a source {node.tag}"
                        )
                elif node.tag in {"site", "camera", "light", "plugin"}:
                    if parent.tag != "body" and allowed is not None:
                        raise ConversionError(
                            f"{path}: component additions require an owned body"
                        )
                    add(parent, node)
                else:
                    raise ConversionError(
                        f"{path}: {node.tag} would change the source model structure"
                    )

        def add(
            parent: ET.Element,
            node: ET.Element,
            path: Path = path,
            allowed: set | None = allowed,
            config_index: int = config_index,
        ) -> None:
            kind = (
                parent.tag
                if parent.tag in {"actuator", "sensor", "tendon", "equality"}
                else node.tag
            )
            name = node.get("name")
            identity = (
                (kind, name)
                if name
                else (parent.tag, ET.tostring(node, encoding="unicode"))
            )
            claim(identity)
            if name and (kind, name) in originals:
                raise ConversionError(
                    f"{path}: duplicate object definition: {kind} {name}"
                )
            parent.append(node)
            if name:
                created_owners[(kind, name)] = (
                    None if not allowed else config_index
                )

        for section in fragment:
            if (allowed and section.tag in GLOBALS) or (
                allowed is not None and section.tag == "keyframe"
            ):
                raise ConversionError(
                    f"{path}: {section.tag} requires a robot-wide configuration"
                )
            if section.tag == "deformable":
                raise ConversionError(
                    "Deformable geometry belongs to the source model, not XML configuration"
                )
            if section.tag == "worldbody":
                if section.attrib:
                    raise ConversionError(
                        "worldbody update accepts child elements only"
                    )
                world(section, root.find("worldbody"))
            elif section.tag in GLOBALS | {"default"}:
                target = root.find(section.tag)
                if target is None:
                    target = ET.SubElement(root, section.tag)
                settings(target, section, (section.tag,))
            else:
                target = root.find(section.tag)
                if target is None:
                    target = ET.SubElement(root, section.tag)
                attributes(target, section, (section.tag,))
                for node in section:
                    existing = (
                        originals.get(("equality", node.get("name")))
                        if section.tag == "equality"
                        else None
                    )
                    if existing is not None:
                        if node.tag != existing.tag:
                            raise ConversionError(
                                "Cannot change the type of a source mimic equality"
                            )
                        leader = existing.get("joint1")
                        if (
                            allowed is not None
                            and body_owners[("joint", leader)] not in allowed
                        ):
                            raise ConversionError(
                                f"{path}: mimic target outside component"
                            )
                        attributes(
                            existing,
                            node,
                            ("equality", node.get("name")),
                            {"joint1", "joint2", "polycoef", "active"},
                        )
                    else:
                        add(target, node)
        notice(
            exporter.diagnostics,
            "xml_configuration",
            "Applied native XML configuration",
            str(path),
            level="info",
        )
    for kind, name, allowed, index, path in pending_references:
        key = (kind, name)
        if (
            allowed is not None
            and key in body_owners
            and body_owners[key] is not None
            and body_owners[key] not in allowed
        ):
            raise ConversionError(
                f"{path}: reference outside component: {kind} {name}"
            )
        if (
            allowed is not None
            and key in created_owners
            and created_owners[key] not in {None, index}
        ):
            raise ConversionError(
                f"{path}: reference to another component's {kind}: {name}"
            )
    # All attribute types, enums and unrecognized tags are validated by MuJoCo.
    metadata["configuration"] = {
        "files": [
            dict(
                path=str(Path(item.path).resolve()),
                prefix=item.prefix,
                bodies=None if item.bodies is None else list(item.bodies),
            )
            for item in configs
        ],
        "inputs": [str(path) for path in sorted(inputs)],
    }

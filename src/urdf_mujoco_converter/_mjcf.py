"""Translate validated URDF elements into explicit MJCF and source metadata."""

import xml.etree.ElementTree as ET
from typing import Any

import numpy as np

from ._common import (
    ConversionError,
    Diagnostic,
    fmt,
    notice,
    numbers,
    origin,
    pose,
    scalar,
)
from ._mesh import MeshExporter


def _inertial(link: ET.Element) -> dict[str, str] | None:
    node = link.find("inertial")
    attributes = {}
    if node is not None:
        mass, tensor = node.find("mass"), node.find("inertia")
        if mass is None or tensor is None:
            raise ConversionError(
                f"Link {link.get('name')}: inertial requires mass and inertia"
            )
        xyz, rotation = origin(node)
        values = [
            scalar(tensor.get(key), f"inertia.{key}")
            for key in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")
        ]
        xx, yy, zz, xy, xz, yz = values
        matrix = (
            rotation
            @ np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
            @ rotation.T
        )
        attributes = {
            "mass": fmt(scalar(mass.get("value"), "mass")),
            "pos": fmt(xyz),
            "fullinertia": fmt(matrix[(0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)]),
        }
    if not attributes:
        return None
    if "mass" not in attributes or "fullinertia" not in attributes:
        raise ConversionError(
            f"Link {link.get('name')}: explicit inertial needs mass and fullinertia"
        )
    attributes.setdefault("pos", "0 0 0")
    mass = scalar(attributes["mass"], "inertial.mass")
    xx, yy, zz, xy, xz, yz = numbers(
        attributes["fullinertia"], 6, "inertial.fullinertia"
    )
    matrix = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    if mass == 0 and np.count_nonzero(matrix) == 0:
        return None
    eigenvalues = np.linalg.eigvalsh(matrix)
    if (
        mass <= 0
        or eigenvalues[0] <= 0
        or eigenvalues[2] > eigenvalues[:2].sum() + 1e-12 * eigenvalues[2]
    ):
        raise ConversionError(
            f"Link {link.get('name')}: invalid mass/inertia (positive principal moments and triangle inequality required)"
        )
    return attributes


def _joint(joint: ET.Element) -> tuple[dict[str, str], dict[str, Any]]:
    name, kind = joint.get("name"), joint.get("type")
    metadata: dict[str, Any] = {
        "urdf_type": kind,
        "mjcf_joints": [] if kind == "fixed" else [name],
        "source_limits": {},
    }
    limits = joint.find("limit")
    if limits is not None:
        for field in ("effort", "velocity"):
            if field in limits.attrib:
                value = scalar(limits.get(field), f"Joint {name}: {field}")
                if value < 0:
                    raise ConversionError(
                        f"Joint {name}: {field} must be nonnegative"
                    )
                metadata["source_limits"][field] = value
    if kind == "fixed":
        return {}, metadata
    axis_node = joint.find("axis")
    axis = numbers(
        "1 0 0" if axis_node is None else axis_node.get("xyz"),
        3,
        f"Joint {name}: axis",
    )
    norm = np.linalg.norm(axis)
    if norm == 0:
        raise ConversionError(f"Joint {name}: axis must be nonzero")
    attributes = {
        "name": name,
        "type": "slide" if kind == "prismatic" else "hinge",
        "axis": fmt(axis / norm),
        "ref": "0",
        "limited": "false",
    }
    if kind in {"revolute", "prismatic"}:
        if limits is None:
            raise ConversionError(
                f"Joint {name}: a bounded joint requires lower/upper limits"
            )
        lower = scalar(limits.get("lower"), f"Joint {name}: lower")
        upper = scalar(limits.get("upper"), f"Joint {name}: upper")
        if lower >= upper:
            raise ConversionError(
                f"Joint {name}: lower must be smaller than upper"
            )
        attributes.update(limited="true", range=fmt([lower, upper]))
    dynamics = joint.find("dynamics")
    if dynamics is not None:
        for source, target in (
            ("damping", "damping"),
            ("friction", "frictionloss"),
        ):
            if source in dynamics.attrib:
                value = scalar(dynamics.get(source), f"Joint {name}: {source}")
                if value < 0:
                    raise ConversionError(
                        f"Joint {name}: {source} must be nonnegative"
                    )
                attributes[target] = fmt(value)
    return attributes, metadata


def build(
    robot: ET.Element,
    links: dict,
    joints: dict,
    root_name: str,
    exporter: MeshExporter,
    diagnostics: list[Diagnostic],
) -> tuple[ET.Element, dict[str, Any]]:
    """Build MJCF while preserving fixed frames, source physics and mimic."""
    mjcf = ET.Element("mujoco", model=robot.get("name", "robot"))
    ET.SubElement(
        mjcf,
        "compiler",
        angle="radian",
        inertiafromgeom="false",
        fusestatic="false",
        autolimits="true",
    )
    mjcf.append(exporter.asset)
    world = ET.SubElement(mjcf, "worldbody")
    equality = ET.SubElement(mjcf, "equality")
    materials = {item.get("name"): item for item in robot.findall("material")}
    incoming = {
        joint.find("child").get("link"): joint for joint in joints.values()
    }
    outgoing: dict[str, list[str]] = {name: [] for name in links}
    for joint in joints.values():
        outgoing[joint.find("parent").get("link")].append(
            joint.find("child").get("link")
        )
    metadata: dict[str, Any] = {
        "schema_version": 1,
        "generated_by": "urdf-mujoco-converter",
        "joints": {},
    }
    pending = [(root_name, world)]
    while pending:
        name, parent_body = pending.pop()
        link, joint = links[name], incoming.get(name)
        attributes = {"name": name}
        if joint is not None:
            attributes.update(pose(joint))
        body = ET.SubElement(parent_body, "body", attributes)
        inertial = _inertial(link)
        if inertial is not None:
            ET.SubElement(body, "inertial", inertial)
        if joint is not None:
            joint_name = joint.get("name")
            joint_attributes, joint_metadata = _joint(joint)
            metadata["joints"][joint_name] = joint_metadata
            if joint_attributes:
                ET.SubElement(body, "joint", joint_attributes)
            mimic = joint.find("mimic")
            if mimic is not None:
                offset = scalar(
                    mimic.get("offset", "0"),
                    f"Joint {joint_name}: mimic offset",
                )
                multiplier = scalar(
                    mimic.get("multiplier", "1"),
                    f"Joint {joint_name}: mimic multiplier",
                )
                equal_attributes = {
                    "name": f"mimic_{joint_name}",
                    "joint1": joint_name,
                    "joint2": mimic.get("joint"),
                    "polycoef": fmt([offset, multiplier, 0, 0, 0]),
                }
                ET.SubElement(equality, "joint", equal_attributes)
        for role in ("visual", "collision"):
            for index, element in enumerate(link.findall(role)):
                try:
                    _geometry(
                        element,
                        role,
                        name,
                        index,
                        body,
                        materials,
                        exporter,
                    )
                except ConversionError as exc:
                    raise ConversionError(
                        f"Link {name} {role}[{index}]: {exc}"
                    ) from exc
        pending.extend((child, body) for child in reversed(outgoing[name]))
    if any(item["source_limits"] for item in metadata["joints"].values()):
        notice(
            diagnostics,
            "source_limits_metadata_only",
            "URDF effort/velocity limits are recorded in robot.meta.json; downstream controllers must enforce them",
            "joints",
        )
    for tag in ("transmission", "gazebo", "ros2_control"):
        if robot.find(tag) is not None:
            notice(
                diagnostics,
                "downstream_extension",
                f"URDF {tag} elements are not converted",
                tag,
            )
    for tag in ("safety_controller", "calibration"):
        if any(node.find(tag) is not None for node in joints.values()):
            notice(
                diagnostics,
                "downstream_extension",
                f"Joint {tag} elements are not converted",
                "joints",
            )
    return mjcf, metadata


def _geometry(
    element: ET.Element,
    role: str,
    link_name: str,
    index: int,
    body: ET.Element,
    materials: dict,
    exporter: MeshExporter,
) -> None:
    geometry = element.find("geometry")
    if geometry is None or len(geometry) != 1:
        raise ConversionError("Expected exactly one geometry shape")
    shape = geometry[0]
    collision = role == "collision"
    common = pose(element)
    if collision:
        common.update(group="3")
    else:
        common.update(contype="0", conaffinity="0", group="2")
    material = element.find("material")
    override_material = None
    if not collision and material is not None:
        if len(material) == 0:
            material_name = material.get("name")
            if material_name not in materials:
                raise ConversionError(f"Undefined material: {material_name}")
            material = materials[material_name]
        override_material = exporter.urdf_material(material)
    if shape.tag == "mesh":
        parts = exporter.export(
            shape, collision, use_materials=override_material is None
        )
    elif shape.tag == "box":
        size = numbers(shape.get("size"), 3, "box.size") / 2
        parts = [{"type": "box", "size": fmt(size)}]
    elif shape.tag == "sphere":
        size = numbers(shape.get("radius"), 1, "sphere.radius")
        parts = [{"type": "sphere", "size": fmt(size)}]
    elif shape.tag == "cylinder":
        size = np.array(
            [
                scalar(shape.get("radius"), "cylinder.radius"),
                scalar(shape.get("length"), "cylinder.length") / 2,
            ]
        )
        parts = [{"type": "cylinder", "size": fmt(size)}]
    else:
        raise ConversionError(f"Unsupported geometry type: {shape.tag}")
    if shape.tag != "mesh" and (size <= 0).any():
        raise ConversionError("Primitive dimensions must be positive")
    for part_index, part in enumerate(parts):
        attributes = {
            **part,
            **common,
            "name": f"{link_name}_{role}_{index}_{part_index}",
        }
        if override_material is not None:
            attributes["material"] = override_material
        ET.SubElement(body, "geom", attributes)

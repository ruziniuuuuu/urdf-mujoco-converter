"""Validate the URDF tree without maintaining a second robot representation."""

import xml.etree.ElementTree as ET
from pathlib import Path

from ._common import ConversionError

SUPPORTED_JOINTS = {"fixed", "revolute", "continuous", "prismatic"}


def named(elements: list[ET.Element], kind: str) -> dict[str, ET.Element]:
    """Index elements by unique nonempty names."""
    result = {}
    for element in elements:
        name = element.get("name", "")
        if not name or name in result:
            raise ConversionError(f"Missing or duplicate {kind} name: {name!r}")
        result[name] = element
    return result


def read_robot(path: Path) -> tuple[ET.Element, dict, dict, str]:
    """Parse a connected URDF tree and validate scalar mimic references."""
    try:
        robot = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as exc:
        raise ConversionError(f"Cannot read URDF {path}: {exc}") from exc
    if robot.tag != "robot":
        raise ConversionError("Expected an expanded URDF <robot> root")
    if any(
        "{" in node.tag or "${" in str(node.attrib) for node in robot.iter()
    ):
        raise ConversionError("Expand Xacro before conversion")
    links = named(robot.findall("link"), "link")
    joints = named(robot.findall("joint"), "joint")
    if not links:
        raise ConversionError("URDF has no links")
    children = {}
    adjacency = {name: [] for name in links}
    for name, joint in joints.items():
        kind = joint.get("type")
        if kind not in SUPPORTED_JOINTS:
            raise ConversionError(
                f"Joint {name}: unsupported URDF type {kind!r}; planar and floating are not converted"
            )
        parent = joint.find("parent")
        child = joint.find("child")
        parent_name = None if parent is None else parent.get("link")
        child_name = None if child is None else child.get("link")
        if parent_name not in links or child_name not in links:
            raise ConversionError(f"Joint {name}: missing parent or child link")
        if child_name in children:
            raise ConversionError(f"Link {child_name}: multiple parent joints")
        children[child_name] = name
        adjacency[parent_name].append(child_name)
    roots = set(links) - set(children)
    if len(roots) != 1:
        raise ConversionError("URDF must have exactly one root and no cycles")
    root = next(iter(roots))
    pending, visited = [root], set()
    while pending:
        current = pending.pop()
        if current in visited:
            raise ConversionError("URDF link graph contains a cycle")
        visited.add(current)
        pending.extend(adjacency[current])
    if visited != set(links):
        raise ConversionError("URDF link graph is disconnected or cyclic")
    for name, joint in joints.items():
        chain = {name}
        current = joint
        while (mimic := current.find("mimic")) is not None:
            target = mimic.get("joint")
            if (
                target not in joints
                or joints[target].get("type") == "fixed"
                or current.get("type") == "fixed"
            ):
                raise ConversionError(
                    f"Joint {name}: mimic requires existing scalar joints"
                )
            if (current.get("type") == "prismatic") != (
                joints[target].get("type") == "prismatic"
            ):
                raise ConversionError(
                    f"Joint {name}: mimic cannot mix angular and linear units"
                )
            if target in chain:
                raise ConversionError(f"Joint {name}: mimic cycle")
            chain.add(target)
            current = joints[target]
    return robot, links, joints, root

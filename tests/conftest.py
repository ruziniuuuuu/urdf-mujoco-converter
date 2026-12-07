"""Shared fixtures and builders for converter tests."""

from pathlib import Path

import mujoco

INERTIA = (
    '<inertial><mass value="1"/>'
    '<inertia ixx="0.02" iyy="0.03" izz="0.04" ixy="0" ixz="0" iyz="0"/>'
    "</inertial>"
)


def write_urdf(
    tmp_path: Path,
    content: str,
    *,
    name: str = "source.urdf",
    robot_name: str = "test",
) -> Path:
    """Write a minimal <robot> URDF file and return its path."""
    path = tmp_path / name
    path.write_text(f'<robot name="{robot_name}">{content}</robot>')
    return path


def write_config(
    tmp_path: Path,
    xml: str,
    *,
    name: str = "physics.xml",
    root: str = "mujoco",
) -> Path:
    """Write a native MJCF configuration fragment and return its path."""
    path = tmp_path / name
    path.write_text(f"<{root}>{xml}</{root}>")
    return path


def scalar_robot(kind: str = "revolute", *, mimic: bool = True) -> str:
    """Return a 3-joint scalar robot body/joint XML snippet."""
    result = '<link name="base"/>'
    for index, name in enumerate(("leader", "middle", "follower")):
        result += (
            f'<link name="{name}">{INERTIA}</link>'
            f'<joint name="{name}" type="{kind}">'
            f'<parent link="base"/><child link="{name}"/>'
            f'<origin xyz="{index} 0 0"/><axis xyz="0 0 2"/>'
        )
        if kind != "continuous":
            result += '<limit lower="-2" upper="2" effort="10" velocity="3"/>'
        if mimic and index:
            target = "leader" if index == 1 else "middle"
            mult = -0.5 if index == 1 else 1.25
            offset = 0.2 if index == 1 else -0.1
            result += f'<mimic joint="{target}" multiplier="{mult}" offset="{offset}"/>'
        result += "</joint>"
    return result


def compile_mjcf(path: Path) -> mujoco.MjModel:
    """Compile a generated MJCF path with MuJoCo."""
    return mujoco.MjModel.from_xml_path(str(path))

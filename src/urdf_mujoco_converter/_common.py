"""Shared results, diagnostics and numeric XML helpers."""

import logging
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

LOGGER = logging.getLogger("urdf_mujoco_converter")


class ConversionError(ValueError):
    """An input cannot be converted without violating the conversion contract."""


@dataclass(frozen=True)
class Diagnostic:
    """A machine-readable conversion notice with a stable code and context."""

    level: str
    code: str
    message: str
    context: str


@dataclass(frozen=True)
class ConversionResult:
    """Published files, source joint metadata and conversion diagnostics."""

    mjcf_path: Path
    metadata_path: Path
    metadata: dict[str, Any]
    diagnostics: tuple[Diagnostic, ...]


def notice(
    diagnostics: list[Diagnostic],
    code: str,
    message: str,
    context: str,
    *,
    level: str = "warning",
) -> None:
    """Record and log a diagnostic once."""
    diagnostic = Diagnostic(level, code, message, context)
    if diagnostic in diagnostics:
        return
    diagnostics.append(diagnostic)
    LOGGER.log(
        getattr(logging, level.upper()), "[%s] %s: %s", code, context, message
    )


def numbers(value: Any, count: int, context: str) -> np.ndarray:
    """Parse a fixed-length finite numeric vector."""
    try:
        if isinstance(value, str):
            value = value.split()
        result = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ConversionError(
            f"{context}: expected {count} finite numbers"
        ) from exc
    if result.size != count or not np.isfinite(result).all():
        raise ConversionError(f"{context}: expected {count} finite numbers")
    return result


def scalar(value: Any, context: str) -> float:
    """Parse one finite number."""
    return float(numbers(value, 1, context)[0])


def fmt(value: Any) -> str:
    """Format scalars and vectors without unit conversions."""
    return " ".join(
        format(float(x), ".17g") for x in np.asarray(value).reshape(-1)
    )


def origin(element: ET.Element) -> tuple[np.ndarray, np.ndarray]:
    """Return a URDF origin as translation and rotation in the parent frame."""
    node = element.find("origin")
    attributes = {} if node is None else node.attrib
    xyz = numbers(attributes.get("xyz", "0 0 0"), 3, "origin.xyz")
    rpy = numbers(attributes.get("rpy", "0 0 0"), 3, "origin.rpy")
    return xyz, Rotation.from_euler("xyz", rpy).as_matrix()


def pose(element: ET.Element) -> dict[str, str]:
    """Convert a URDF origin to a MuJoCo position and wxyz quaternion."""
    xyz, rotation = origin(element)
    xyzw = Rotation.from_matrix(rotation).as_quat()
    return {"pos": fmt(xyz), "quat": fmt(xyzw[[3, 0, 1, 2]])}

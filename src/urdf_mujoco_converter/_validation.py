"""Validate the native result and preserve source physics across XML composition."""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from ._common import ConversionError, notice


def compile_model(root: ET.Element, path: Path) -> mujoco.MjModel:
    """Write and compile the complete native document, retaining useful errors."""
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    try:
        model = mujoco.MjModel.from_xml_path(str(path))
        # MuJoCo warns but can accept NaN input; never publish such a model.
        for owner in (model, model.opt):
            for name in dir(owner):
                if name.startswith("_"):
                    continue
                value = getattr(owner, name)
                if isinstance(value, float) or (
                    isinstance(value, np.ndarray)
                    and np.issubdtype(value.dtype, np.floating)
                ):
                    if not np.isfinite(value).all():
                        raise ConversionError(
                            f"Nonfinite compiled MJCF field: {name}"
                        )
        return model
    except ValueError as exc:
        raise ConversionError(f"MuJoCo compilation failed: {exc}") from exc


def preserve_source(before: mujoco.MjModel, after: mujoco.MjModel) -> None:
    """Reject indirect compiler/default changes to URDF topology and physics."""
    for field in ("nbody", "njnt", "ngeom", "nq", "nv"):
        if getattr(before, field) != getattr(after, field):
            raise ConversionError(
                f"XML configuration changes source topology: {field}"
            )
    for kind, count in (
        ("body", before.nbody),
        ("joint", before.njnt),
        ("geom", before.ngeom),
    ):
        if any(
            getattr(before, kind)(i).name != getattr(after, kind)(i).name
            for i in range(count)
        ):
            raise ConversionError(
                f"XML configuration changes source {kind} identities"
            )
    fields = (
        "body_parentid",
        "body_pos",
        "body_quat",
        "body_mass",
        "body_inertia",
        "body_ipos",
        "body_iquat",
        "jnt_bodyid",
        "jnt_type",
        "jnt_pos",
        "jnt_axis",
        "jnt_range",
        "jnt_limited",
        "qpos0",
        "geom_bodyid",
        "geom_type",
        "geom_pos",
        "geom_quat",
        "geom_size",
    )
    for field in fields:
        if not np.allclose(
            getattr(before, field),
            getattr(after, field),
            rtol=1e-10,
            atol=1e-14,
        ):
            raise ConversionError(
                f"XML configuration changes source geometry/physics: {field}"
            )
    if after.nmesh < before.nmesh or after.neq < before.neq:
        raise ConversionError(
            "XML configuration removed source meshes or mimic constraints"
        )
    for field in ("eq_type", "eq_obj1id", "eq_obj2id", "eq_data", "eq_active0"):
        if not np.allclose(
            getattr(before, field),
            getattr(after, field)[: before.neq],
            rtol=1e-10,
            atol=1e-14,
        ):
            raise ConversionError(
                f"XML configuration changes source mimic semantics: {field}"
            )
    for index in range(before.nmesh):
        for field, adr, count in (
            ("mesh_vert", "mesh_vertadr", "mesh_vertnum"),
            ("mesh_face", "mesh_faceadr", "mesh_facenum"),
        ):
            a, b = getattr(before, adr)[index], getattr(after, adr)[index]
            na, nb = getattr(before, count)[index], getattr(after, count)[index]
            if na != nb or not np.allclose(
                getattr(before, field)[a : a + na],
                getattr(after, field)[b : b + nb],
                rtol=1e-10,
                atol=1e-14,
            ):
                raise ConversionError(
                    f"XML configuration changes source mesh {index}"
                )


def actuator_metadata(
    root: ET.Element, model: mujoco.MjModel, diagnostics: list
) -> dict:
    """Resolve position damping to explicit kv and describe actual actuators.

    Default-class damping ratios are resolved using the compiled model too.
    Removing them from defaults prevents a later importer from resolving them
    differently; each affected position actuator receives its native value.
    """
    ratios = list(root.findall(".//position[@dampratio]"))
    actuators = (
        list(root.find("actuator")) if root.find("actuator") is not None else []
    )
    if ratios:
        for node in ratios:
            node.attrib.pop("dampratio")
        for index, node in enumerate(actuators):
            if node.tag == "position":
                node.set("kv", str(float(-model.actuator_biasprm[index, 2])))
        notice(
            diagnostics,
            "resolved_damping_ratio",
            "Resolved native position damping ratios to explicit kv",
            "actuator",
            level="info",
        )
    records = []
    for index, node in enumerate(actuators):
        joint = None
        if model.actuator_trntype[index] in (
            mujoco.mjtTrn.mjTRN_JOINT,
            mujoco.mjtTrn.mjTRN_JOINTINPARENT,
        ):
            joint = model.joint(model.actuator_trnid[index, 0]).name
        records.append(
            {
                "name": model.actuator(index).name,
                "type": node.tag,
                "joint": joint,
                "gainprm": model.actuator_gainprm[index].tolist(),
                "biasprm": model.actuator_biasprm[index].tolist(),
                "ctrlrange": model.actuator_ctrlrange[index].tolist(),
                "forcerange": model.actuator_forcerange[index].tolist(),
                "ctrllimited": bool(model.actuator_ctrllimited[index]),
                "forcelimited": bool(model.actuator_forcelimited[index]),
            }
        )
    return {"actuators": records, "resolved_damping_ratios": bool(ratios)}

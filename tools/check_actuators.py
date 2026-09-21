"""Compare joint-actuator imports against native MuJoCo in a Newton environment.

Usage: python tools/check_actuators.py robot.xml robot.usda
This checks actuator parameters and sampled forces, not all MJCF feature semantics.
Unsupported actuator transmissions/ambiguous targets fail explicitly.
"""

import argparse
import json
import warnings

import mujoco
import newton
import numpy as np
from newton.solvers import SolverMuJoCo
from newton.usd import SchemaResolverMjc, SchemaResolverNewton


def check(xml: str, usd: str) -> list[dict]:
    """Check both import routes without modifying input assets or inertials."""
    original = mujoco.MjModel.from_xml_path(xml)
    targets = {}
    for index in range(original.nu):
        if original.actuator_trntype[index] != mujoco.mjtTrn.mjTRN_JOINT:
            raise ValueError("This check requires joint transmissions")
        name = original.joint(original.actuator_trnid[index, 0]).name
        if name in targets:
            raise ValueError("This check requires one actuator per joint")
        targets[name] = index
    results = []
    for route in ("xml", "usd"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            builder = newton.ModelBuilder()
            SolverMuJoCo.register_custom_attributes(builder)
            if route == "xml":
                builder.add_mjcf(xml, collapse_fixed_joints=False)
            else:
                builder.add_usd(
                    usd,
                    collapse_fixed_joints=False,
                    schema_resolvers=[
                        SchemaResolverMjc(),
                        SchemaResolverNewton(),
                    ],
                )
            model = builder.finalize(device="cpu")
            solver = SolverMuJoCo(
                model, use_mujoco_cpu=True, disable_contacts=True
            )
            imported = solver.mj_model
            if (imported.nv, imported.nu, imported.neq) != (
                original.nv,
                original.nu,
                original.neq,
            ):
                raise ValueError(
                    f"{route}: articulation/actuator/equality counts changed"
                )
            np.testing.assert_allclose(
                imported.body_mass.sum(), original.body_mass.sum(), rtol=1e-6
            )
            mapping = []
            for index in range(imported.nu):
                name = imported.joint(imported.actuator_trnid[index, 0]).name
                matches = [
                    old
                    for target, old in targets.items()
                    if name == target or name.endswith("_" + target)
                ]
                if len(matches) != 1 or matches[0] in mapping:
                    raise ValueError(
                        f"{route}: ambiguous imported actuator target: {name}"
                    )
                old = matches[0]
                mapping.append(old)
                for field in (
                    "actuator_trntype",
                    "actuator_dyntype",
                    "actuator_gaintype",
                    "actuator_biastype",
                    "actuator_gainprm",
                    "actuator_biasprm",
                    "actuator_dynprm",
                    "actuator_gear",
                    "actuator_ctrllimited",
                    "actuator_ctrlrange",
                    "actuator_forcelimited",
                    "actuator_forcerange",
                ):
                    np.testing.assert_allclose(
                        getattr(imported, field)[index],
                        getattr(original, field)[old],
                        rtol=1e-5,
                        atol=1e-6,
                        err_msg=f"{route}: {name}: {field}",
                    )
            expected, actual = mujoco.MjData(original), mujoco.MjData(imported)
            expected.ctrl[:] = actual.ctrl[:] = 0.2
            expected.qvel[:] = actual.qvel[:] = 0.02
            mujoco.mj_forward(original, expected)
            mujoco.mj_forward(imported, actual)
            np.testing.assert_allclose(
                actual.actuator_force,
                expected.actuator_force[mapping],
                rtol=1e-5,
                atol=1e-6,
            )
            results.append(
                dict(
                    route=route,
                    actuators=imported.nu,
                    dofs=imported.nv,
                    equalities=imported.neq,
                    sampled_forces="passed",
                    warnings=[str(item.message) for item in caught],
                )
            )
    return results


def main() -> None:
    """Fail on lost actuator semantics; report importer warnings separately."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml")
    parser.add_argument("usd")
    args = parser.parse_args()
    print(json.dumps(check(args.xml, args.usd), indent=2))


if __name__ == "__main__":
    main()

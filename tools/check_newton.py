"""Optional CPU integration check for examples/mimic.urdf and physics.xml.

Run in the isolated Newton environment described in docs/newton-compatibility.md.
"""

import argparse
import importlib.metadata
import json
import math
import warnings

import mujoco
import newton
import numpy as np
import warp as wp
from newton.solvers import SolverMuJoCo
from newton.usd import SchemaResolverMjc, SchemaResolverNewton


def source_joint_name(name: str) -> str:
    """Resolve fixture names after Newton sanitizes hierarchical backend labels."""
    matches = [
        role
        for role in ("leader", "middle", "follower")
        if name == role
        or name.endswith("/" + role)
        or name.endswith("_" + role)
    ]
    assert len(matches) == 1, name
    return matches[0]


def joint_indices(model: mujoco.MjModel) -> dict[str, int]:
    """Resolve unambiguous fixture joint names without assuming state ordering."""
    return {
        source_joint_name(
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        ): i
        for i in range(model.njnt)
    }


def check_case(case: dict, route: str) -> dict:
    """Check imported constraint data and a driven one-second trajectory."""
    with wp.ScopedDevice("cpu"), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        SolverMuJoCo.register_custom_attributes(builder)
        if route == "xml":
            builder.add_mjcf(case["xml"], collapse_fixed_joints=False)
        else:
            builder.add_usd(
                case["usd"],
                collapse_fixed_joints=False,
                schema_resolvers=[SchemaResolverMjc(), SchemaResolverNewton()],
            )
        model = builder.finalize(device="cpu")
        solver = SolverMuJoCo(
            model,
            use_mujoco_cpu=True,
            disable_contacts=True,
            integrator="implicitfast",
            iterations=100,
        )
        mj = solver.mj_model
        indices = joint_indices(mj)
        expected = {
            (follower, leader): (offset, multiplier)
            for follower, leader, offset, multiplier in case["relations"]
        }
        assert mj.neq == len(expected), (mj.neq, expected)
        assert model.constraint_mimic_count == len(expected)
        actual = {}
        for i in range(mj.neq):
            assert mj.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT
            follower = source_joint_name(
                mujoco.mj_id2name(
                    mj, mujoco.mjtObj.mjOBJ_JOINT, int(mj.eq_obj1id[i])
                )
            )
            leader = source_joint_name(
                mujoco.mj_id2name(
                    mj, mujoco.mjtObj.mjOBJ_JOINT, int(mj.eq_obj2id[i])
                )
            )
            offset, multiplier = expected[(follower, leader)]
            np.testing.assert_allclose(
                mj.eq_data[i, :5],
                [offset, multiplier, 0, 0, 0],
                rtol=0,
                atol=2e-7,
            )
            np.testing.assert_allclose(
                mj.eq_solref[i], [0.005, 1], rtol=0, atol=2e-7
            )
            np.testing.assert_allclose(
                mj.eq_solimp[i], [0.99, 0.999, 0.001, 0.5, 2], rtol=0, atol=2e-7
            )
            assert solver.mj_data.eq_active[i]
            actual[f"{follower}->{leader}"] = mj.eq_data[i, :2].tolist()
        for joint_id in indices.values():
            dof = mj.jnt_dofadr[joint_id]
            np.testing.assert_allclose(
                [
                    mj.dof_damping[dof],
                    mj.dof_armature[dof],
                    mj.dof_frictionloss[dof],
                ],
                [0.3, 0.1, 0.02],
                rtol=0,
                atol=2e-7,
            )

        names = ["leader", *[r[0] for r in case["relations"]]]
        labels = {
            label.rsplit("/", 1)[-1]: i
            for i, label in enumerate(model.joint_label)
        }
        qs, qds = model.joint_q_start.numpy(), model.joint_qd_start.numpy()
        q_index = {name: int(qs[labels[name]]) for name in names}
        v_index = {name: int(qds[labels[name]]) for name in names}
        positions, velocities = {"leader": 0.2}, {"leader": 0.1}
        for follower, leader, offset, multiplier in case["relations"]:
            positions[follower] = offset + multiplier * positions[leader]
            velocities[follower] = multiplier * velocities[leader]
        q, qd = model.joint_q.numpy(), model.joint_qd.numpy()
        for name in names:
            q[q_index[name]], qd[v_index[name]] = (
                positions[name],
                velocities[name],
            )
        model.joint_q.assign(q)
        model.joint_qd.assign(qd)
        state_in, state_out = model.state(), model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
        control = model.control()
        forces = control.joint_f.numpy()

        baseline = mujoco.MjModel.from_xml_path(case["xml"])
        baseline.opt.iterations = 100
        baseline.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        baseline.opt.timestep = 0.001
        data = mujoco.MjData(baseline)
        baseline_indices = joint_indices(baseline)
        bq = {
            name: int(baseline.jnt_qposadr[i])
            for name, i in baseline_indices.items()
        }
        bv = {
            name: int(baseline.jnt_dofadr[i])
            for name, i in baseline_indices.items()
        }
        for name in names:
            data.qpos[bq[name]], data.qvel[bv[name]] = (
                positions[name],
                velocities[name],
            )
        mujoco.mj_forward(baseline, data)

        max_residual = max_velocity_residual = max_baseline_residual = (
            max_delta
        ) = 0.0
        trajectory = []
        for step in range(1000):
            effort = 0.1 + 0.05 * math.sin(step * 0.001 * 2 * math.pi)
            forces.fill(0)
            forces[v_index["leader"]] = effort
            control.joint_f.assign(forces)
            state_in.clear_forces()
            solver.step(state_in, state_out, control, None, 0.001)
            state_in, state_out = state_out, state_in
            data.qfrc_applied.fill(0)
            data.qfrc_applied[bv["leader"]] = effort
            mujoco.mj_step(baseline, data)
            q, qd = state_in.joint_q.numpy(), state_in.joint_qd.numpy()
            assert np.isfinite(q).all() and np.isfinite(qd).all()
            for follower, leader, offset, multiplier in case["relations"]:
                max_residual = max(
                    max_residual,
                    abs(
                        float(q[q_index[follower]])
                        - offset
                        - multiplier * float(q[q_index[leader]])
                    ),
                )
                max_velocity_residual = max(
                    max_velocity_residual,
                    abs(
                        float(qd[v_index[follower]])
                        - multiplier * float(qd[v_index[leader]])
                    ),
                )
                max_baseline_residual = max(
                    max_baseline_residual,
                    abs(
                        data.qpos[bq[follower]]
                        - offset
                        - multiplier * data.qpos[bq[leader]]
                    ),
                )
            max_delta = max(
                max_delta,
                max(
                    abs(float(q[q_index[name]]) - data.qpos[bq[name]])
                    for name in names
                ),
            )
            if step % 10 == 0:
                trajectory.append([float(q[q_index[name]]) for name in names])
        motion = abs(float(q[q_index["leader"]]) - positions["leader"])
        assert motion > 1e-3, motion
        assert max_residual < 1e-4, max_residual
        assert max_delta < 2e-4, max_delta
        assert not np.any(solver.mj_data.warning.number), (
            solver.mj_data.warning.number
        )
        messages = [str(w.message) for w in caught]
        assert not messages, messages
        return {
            "case": case["name"],
            "route": route,
            "passed": True,
            "equalities": actual,
            "max_position_residual": max_residual,
            "max_velocity_residual": max_velocity_residual,
            "max_native_position_residual": float(max_baseline_residual),
            "max_position_difference_from_native": float(max_delta),
            "leader_motion": motion,
            "warnings": messages,
            "trajectory": trajectory,
        }


def main() -> None:
    """Compare direct MJCF and official USD imports with native MuJoCo."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml")
    parser.add_argument("usd")
    arguments = parser.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    case = {
        "name": "generated_mimic_chain",
        "xml": arguments.xml,
        "usd": arguments.usd,
        "relations": [
            ("middle", "leader", 0.2, -0.5),
            ("follower", "middle", -0.1, 1.25),
        ],
    }
    results = [check_case(case, route) for route in ("xml", "usd")]
    for result in results:
        result.pop("trajectory")
    versions = {
        p: importlib.metadata.version(p)
        for p in ("newton", "mujoco", "newton-usd-schemas", "usd-core")
    }
    print(
        json.dumps(
            {
                "versions": versions,
                "steps": 1000,
                "dt": 0.001,
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

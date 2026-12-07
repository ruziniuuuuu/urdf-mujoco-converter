"""URDF graph validation, joint semantics, mimic chains and extension notices."""

import json

import mujoco
import numpy as np
import pytest
from conftest import (
    INERTIA,
    compile_mjcf,
    scalar_robot,
    write_config,
    write_urdf,
)

from urdf_mujoco_converter import ConversionError, convert


@pytest.mark.parametrize(
    "raw_xml,match",
    [
        ("<notrobot/>", "Expected an expanded URDF"),
        ("<robot name='bad'", "Cannot read URDF"),
        (
            '<robot name="x" xmlns:xacro="http://www.ros.org/wiki/xacro">'
            '<xacro:property name="a" value="1"/><link name="base"/></robot>',
            "Expand Xacro",
        ),
        (
            '<robot name="x"><link name="${prefix}base"/></robot>',
            "Expand Xacro",
        ),
        ('<robot name="empty"/>', "no links"),
        (
            '<robot name="dup"><link name="a"/><link name="a"/></robot>',
            "duplicate link",
        ),
        ('<robot name="unnamed"><link/></robot>', "Missing or duplicate link"),
        (
            '<robot name="dupj"><link name="a"/><link name="b"/><link name="c"/>'
            '<joint name="j" type="fixed"><parent link="a"/><child link="b"/></joint>'
            '<joint name="j" type="fixed"><parent link="a"/><child link="c"/></joint></robot>',
            "duplicate joint",
        ),
        (
            '<robot name="missing"><link name="a"/>'
            '<joint name="j" type="fixed"><parent link="a"/><child link="nope"/></joint></robot>',
            "missing parent or child",
        ),
        (
            '<robot name="multiparent"><link name="a"/><link name="b"/><link name="c"/>'
            '<joint name="j1" type="fixed"><parent link="a"/><child link="c"/></joint>'
            '<joint name="j2" type="fixed"><parent link="b"/><child link="c"/></joint></robot>',
            "multiple parent joints",
        ),
        (
            '<robot name="disconnected"><link name="a"/><link name="b"/></robot>',
            "exactly one root",
        ),
        (
            '<robot name="cycle"><link name="a"/><link name="b"/>'
            '<joint name="j1" type="fixed"><parent link="a"/><child link="b"/></joint>'
            '<joint name="j2" type="fixed"><parent link="b"/><child link="a"/></joint></robot>',
            "exactly one root",
        ),
    ],
    ids=[
        "non-robot-root",
        "malformed-xml",
        "xacro-namespace",
        "xacro-substitution",
        "no-links",
        "duplicate-link",
        "unnamed-link",
        "duplicate-joint",
        "missing-child-link",
        "multiple-parents",
        "disconnected-graph",
        "cyclic-graph",
    ],
)
def test_urdf_structure_errors(tmp_path, raw_xml, match):
    path = tmp_path / "invalid.urdf"
    path.write_text(raw_xml)
    with pytest.raises(ConversionError, match=match):
        convert(path, tmp_path / "out")


@pytest.mark.parametrize("kind", ["planar", "floating", "unknown"])
def test_unsupported_joints_are_errors(tmp_path, kind):
    with pytest.raises(ConversionError, match="unsupported URDF type"):
        convert(write_urdf(tmp_path, scalar_robot(kind)), tmp_path / "out")


def test_continuous_joint_and_urdf_dynamics(tmp_path):
    content = (
        f'<link name="base"/><link name="wheel">{INERTIA}</link>'
        '<joint name="spin" type="continuous">'
        '<parent link="base"/><child link="wheel"/>'
        '<axis xyz="0 1 0"/>'
        '<dynamics damping="0.4" friction="0.2"/>'
        "</joint>"
    )
    result = convert(write_urdf(tmp_path, content), tmp_path / "out")
    model = compile_mjcf(result.mjcf_path)
    assert model.njnt == 1
    assert model.jnt_type[0] == mujoco.mjtJoint.mjJNT_HINGE
    assert not model.jnt_limited[0]
    assert model.dof_damping[0] == pytest.approx(0.4)
    assert model.dof_frictionloss[0] == pytest.approx(0.2)
    assert result.metadata["joints"]["spin"]["urdf_type"] == "continuous"


@pytest.mark.parametrize("kind", ["revolute", "prismatic"])
def test_mimic_chain_metadata_and_dynamics(tmp_path, kind):
    result = convert(
        write_urdf(tmp_path, scalar_robot(kind)),
        tmp_path / "out",
        config=write_config(
            tmp_path,
            '<worldbody><body name="leader">'
            '<joint name="leader" damping="0.3" armature="0.01"/>'
            "</body></worldbody>"
            '<equality><joint name="mimic_middle" solref="0.002 1"/></equality>',
        ),
    )
    model = compile_mjcf(result.mjcf_path)
    assert model.neq == 2
    np.testing.assert_allclose(
        model.eq_data[:, :5], [[0.2, -0.5, 0, 0, 0], [-0.1, 1.25, 0, 0, 0]]
    )
    np.testing.assert_allclose(model.eq_solref[0], [0.002, 1])
    assert model.dof_damping[0] == 0.3
    assert model.dof_armature[0] == 0.01
    data = mujoco.MjData(model)
    model.opt.gravity[:] = 0
    for _ in range(1000):
        mujoco.mj_step(model, data)
    leader, middle, follower = data.qpos
    assert abs(middle - (0.2 - 0.5 * leader)) < 1e-5
    assert abs(follower - (-0.1 + 1.25 * middle)) < 1e-5
    metadata = json.loads(result.metadata_path.read_text())
    assert metadata == result.metadata
    assert metadata["joints"]["leader"] == {
        "urdf_type": kind,
        "mjcf_joints": ["leader"],
        "source_limits": {"effort": 10.0, "velocity": 3.0},
    }
    assert any(
        item.code == "source_limits_metadata_only"
        for item in result.diagnostics
    )


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda s: s.replace('joint="leader"', 'joint="follower"'), "cycle"),
        (
            lambda s: s.replace('joint="leader"', 'joint="missing"'),
            "existing scalar",
        ),
        (
            lambda s: s.replace('xyz="0 0 2"', 'xyz="0 0 0"'),
            "axis must be nonzero",
        ),
        (
            lambda s: s.replace('lower="-2"', 'lower="3"'),
            "lower must be smaller",
        ),
        (
            lambda s: s.replace(
                '<limit lower="-2" upper="2" effort="10" velocity="3"/>', ""
            ),
            "requires lower/upper limits",
        ),
        (
            lambda s: s.replace('effort="10"', 'effort="-1"'),
            "effort must be nonnegative",
        ),
        (
            lambda s: s.replace('velocity="3"', 'velocity="-2"'),
            "velocity must be nonnegative",
        ),
    ],
    ids=[
        "mimic-cycle",
        "mimic-missing-target",
        "zero-axis",
        "inverted-limits",
        "missing-limits",
        "negative-effort",
        "negative-velocity",
    ],
)
def test_joint_semantic_errors(tmp_path, mutation, match):
    with pytest.raises(ConversionError, match=match):
        convert(
            write_urdf(tmp_path, mutation(scalar_robot())), tmp_path / "out"
        )


@pytest.mark.parametrize(
    "content,match",
    [
        (
            f'<link name="a"/><link name="b">{INERTIA}</link><link name="c">{INERTIA}</link>'
            '<joint name="j1" type="fixed"><parent link="a"/><child link="b"/></joint>'
            '<joint name="j2" type="revolute"><parent link="a"/><child link="c"/>'
            '<limit lower="-1" upper="1"/><mimic joint="j1"/></joint>',
            "existing scalar",
        ),
        (
            f'<link name="a"/><link name="b">{INERTIA}</link><link name="c">{INERTIA}</link>'
            '<joint name="j1" type="revolute"><parent link="a"/><child link="b"/>'
            '<limit lower="-1" upper="1"/></joint>'
            '<joint name="j2" type="prismatic"><parent link="a"/><child link="c"/>'
            '<limit lower="-1" upper="1"/><mimic joint="j1"/></joint>',
            "cannot mix angular and linear",
        ),
        (
            f'<link name="a"/><link name="b">{INERTIA}</link>'
            '<joint name="j1" type="continuous"><parent link="a"/><child link="b"/>'
            '<dynamics damping="-0.5"/></joint>',
            "damping must be nonnegative",
        ),
        (
            f'<link name="a"/><link name="b">{INERTIA}</link>'
            '<joint name="j1" type="continuous"><parent link="a"/><child link="b"/>'
            '<dynamics friction="-0.1"/></joint>',
            "friction must be nonnegative",
        ),
    ],
    ids=[
        "mimic-fixed-target",
        "mimic-mixed-units",
        "negative-damping",
        "negative-friction",
    ],
)
def test_mimic_and_dynamics_validation(tmp_path, content, match):
    with pytest.raises(ConversionError, match=match):
        convert(write_urdf(tmp_path, content), tmp_path / "out")


def test_downstream_extension_diagnostics(tmp_path):
    content = (
        f'<link name="base"/><link name="tip">{INERTIA}</link>'
        '<joint name="j" type="revolute"><parent link="base"/><child link="tip"/>'
        '<limit lower="-1" upper="1"/>'
        '<safety_controller k_velocity="1"/><calibration rising="0"/></joint>'
        '<transmission name="t"/><gazebo/><ros2_control name="rc"/>'
    )
    result = convert(write_urdf(tmp_path, content), tmp_path / "out")
    contexts = {
        (d.code, d.context, d.message)
        for d in result.diagnostics
        if d.code == "downstream_extension"
    }
    assert len(contexts) == 5
    for tag in ("transmission", "gazebo", "ros2_control"):
        assert any(c == tag for _, c, _ in contexts)
    for tag in ("safety_controller", "calibration"):
        assert any(tag in msg for _, _, msg in contexts)

"""Transactional publication, output ownership, CLI and checked-in examples."""

from pathlib import Path

import pytest
from conftest import compile_mjcf, scalar_robot, write_config, write_urdf

from urdf_mujoco_converter import ConversionError, convert
from urdf_mujoco_converter.cli import main

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_failed_reconversion_preserves_owned_output(tmp_path):
    urdf = write_urdf(tmp_path, scalar_robot())
    output = tmp_path / "out"
    result = convert(urdf, output)
    original = result.mjcf_path.read_bytes()
    (output / "old-owned-file").write_text("stale")
    urdf.write_text(
        urdf.read_text().replace('type="revolute"', 'type="planar"')
    )
    with pytest.raises(ConversionError):
        convert(urdf, output)
    assert result.mjcf_path.read_bytes() == original
    write_urdf(tmp_path, scalar_robot())
    convert(urdf, output)
    assert not (output / "old-owned-file").exists()


def test_output_ownership_and_safety_guards(tmp_path):
    urdf = write_urdf(tmp_path, scalar_robot())

    # Empty existing directory is accepted.
    empty = tmp_path / "empty"
    empty.mkdir()
    convert(urdf, empty)
    assert (empty / "robot.xml").is_file()

    # Different source URDF cannot replace an owned directory.
    another = tmp_path / "another.urdf"
    another.write_bytes(urdf.read_bytes())
    with pytest.raises(ConversionError, match="different source"):
        convert(another, empty)

    # Nonempty unowned directory is protected.
    unowned = tmp_path / "unowned"
    unowned.mkdir()
    (unowned / "important").write_text("keep")
    with pytest.raises(ConversionError, match="unowned"):
        convert(urdf, unowned)
    assert (unowned / "important").read_text() == "keep"

    # Output directory cannot contain source URDF or config.
    with pytest.raises(ConversionError, match="contain the source"):
        convert(urdf, tmp_path)
    cfg_dir = tmp_path / "cfg_out"
    cfg_dir.mkdir()
    cfg = write_config(cfg_dir, '<option iterations="20"/>')
    with pytest.raises(ConversionError, match="contain the configuration"):
        convert(urdf, cfg_dir, config=cfg)

    # Output cannot be a regular file or symlink.
    file_target = tmp_path / "a_file"
    file_target.write_text("x")
    with pytest.raises(ConversionError, match="not a directory"):
        convert(urdf, file_target)

    link_target = tmp_path / "link_out"
    link_target.symlink_to(empty)
    with pytest.raises(ConversionError, match="symlink"):
        convert(urdf, link_target)

    # Sibling lock file rejects concurrent conversion.
    locked = tmp_path / "locked_out"
    lock_file = tmp_path / ".locked_out.conversion.lock"
    lock_file.write_text("")
    try:
        with pytest.raises(ConversionError, match="locked"):
            convert(urdf, locked)
    finally:
        lock_file.unlink()


def test_cli_success_and_error_handling(tmp_path, monkeypatch, capsys):
    urdf = write_urdf(tmp_path, scalar_robot())
    cfg1 = write_config(tmp_path, '<option iterations="25"/>', name="c1.xml")
    cfg2 = write_config(
        tmp_path,
        '<worldbody><body name="leader"><joint name="leader" damping="0.2"/></body></worldbody>',
        name="c2.xml",
    )
    out = tmp_path / "cli_out"
    monkeypatch.setattr(
        "sys.argv",
        [
            "urdf-mujoco-converter",
            str(urdf),
            str(out),
            "--config",
            str(cfg1),
            "--config",
            str(cfg2),
            "--package",
            f"robot={tmp_path}",
        ],
    )
    assert main() == 0
    printed = Path(capsys.readouterr().out.strip())
    assert printed == out / "robot.xml"
    model = compile_mjcf(printed)
    assert model.opt.iterations == 25
    assert model.dof_damping[0] == pytest.approx(0.2)

    # ConversionError exits with status 1.
    monkeypatch.setattr(
        "sys.argv",
        ["urdf-mujoco-converter", str(tmp_path / "missing.urdf"), str(out)],
    )
    assert main() == 1

    # Malformed or duplicate --package raises SystemExit(2) via argparse.
    monkeypatch.setattr(
        "sys.argv",
        [
            "urdf-mujoco-converter",
            str(urdf),
            str(out),
            "--package",
            "badformat",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2


def test_checked_in_examples_convert_and_compile(tmp_path):
    result = convert(
        REPO_ROOT / "examples" / "mimic.urdf",
        tmp_path / "example_out",
        config=REPO_ROOT / "examples" / "physics.xml",
    )
    model = compile_mjcf(result.mjcf_path)
    assert model.njnt == 3
    assert model.neq == 2
    assert model.dof_damping[0] == pytest.approx(0.3)
    assert model.dof_armature[0] == pytest.approx(0.1)

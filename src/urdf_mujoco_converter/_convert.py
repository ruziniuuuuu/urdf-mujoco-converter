"""Transactional conversion orchestration and the public Python entry point."""

import json
import shutil
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

from ._common import LOGGER, ConversionError, ConversionResult
from ._config import MjcfConfig, apply_configs, configurations
from ._mesh import MeshExporter
from ._mjcf import build
from ._urdf import read_robot
from ._validation import actuator_metadata, compile_model, preserve_source


def _owned(output: Path, source: Path) -> None:
    if not output.exists():
        return
    if not output.is_dir():
        raise ConversionError(f"Output is not a directory: {output}")
    if not any(output.iterdir()):
        return
    try:
        metadata = json.loads((output / "robot.meta.json").read_text())
    except (OSError, ValueError) as exc:
        raise ConversionError(
            f"Refusing to replace an unowned output directory: {output}"
        ) from exc
    if (
        not isinstance(metadata, dict)
        or metadata.get("generated_by") != "urdf-mujoco-converter"
    ):
        raise ConversionError(
            f"Refusing to replace an unowned output directory: {output}"
        )
    if metadata.get("source_urdf") != str(source):
        raise ConversionError(
            f"Output belongs to a different source URDF: {output}"
        )


def convert(
    urdf_path: str | Path,
    output_dir: str | Path,
    *,
    config: str
    | Path
    | MjcfConfig
    | Sequence[str | Path | MjcfConfig]
    | None = None,
    packages: Mapping[str, str | Path] | None = None,
    allow_convex_hull: bool = False,
) -> ConversionResult:
    """Convert an expanded URDF into a validated, self-contained MJCF directory.

    Args:
        urdf_path: Expanded URDF file with local or package:// resource paths.
        output_dir: Directory owned exclusively by this conversion.
        config: Native XML path, scoped MjcfConfig, or a sequence of these.
        packages: Explicit ROS package-name to directory mapping.
        allow_convex_hull: Permit and report convex-hull collision approximation.

    Returns:
        Published file paths, source metadata and structured diagnostics.

    Raises:
        ConversionError: Invalid input, unsupported features, compilation failure
            or unsafe output destination. Existing output survives conversion errors.
        OSError: Filesystem operation failed.
    """
    source = Path(urdf_path).resolve()
    destination = Path(output_dir).absolute()
    if destination.is_symlink():
        raise ConversionError("Output directory must not be a symlink")
    destination = destination.resolve()
    if source.is_relative_to(destination):
        raise ConversionError(
            "Output directory must not contain the source URDF"
        )
    if isinstance(config, (str, Path)) and Path(
        config
    ).resolve().is_relative_to(destination):
        raise ConversionError(
            "Output directory must not contain the configuration"
        )
    settings = configurations(config)
    robot, links, joints, root = read_robot(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock_path = destination.parent / f".{destination.name}.conversion.lock"
    try:
        lock = lock_path.open("x")
    except FileExistsError as exc:
        raise ConversionError(
            f"Output is locked by another conversion: {lock_path}"
        ) from exc
    stage = None
    try:
        _owned(destination, source)
        stage = Path(
            tempfile.mkdtemp(
                prefix=f".{destination.name}.stage-", dir=destination.parent
            )
        )
        diagnostics = []
        exporter = MeshExporter(
            source,
            stage,
            destination,
            {name: Path(path) for name, path in (packages or {}).items()},
            ET.Element("asset"),
            diagnostics,
            allow_convex_hull,
        )
        mjcf, metadata = build(
            robot, links, joints, root, exporter, diagnostics
        )
        metadata["source_urdf"] = str(source)
        xml_path = stage / "robot.xml"
        baseline = compile_model(mjcf, xml_path)
        apply_configs(mjcf, settings, exporter, metadata)
        model = compile_model(mjcf, xml_path) if settings else baseline
        preserve_source(baseline, model)
        metadata["simulation_profile"] = actuator_metadata(
            mjcf, model, diagnostics
        )
        if metadata["simulation_profile"]["resolved_damping_ratios"]:
            resolved = compile_model(mjcf, xml_path)
            preserve_source(model, resolved)
        LOGGER.info(
            "Validated MJCF: %d actuators, %d sensors", model.nu, model.nsensor
        )
        metadata["diagnostics"] = [asdict(item) for item in diagnostics]
        (stage / "robot.meta.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        backup = None
        if destination.exists():
            backup = Path(
                tempfile.mkdtemp(
                    prefix=f".{destination.name}.backup-",
                    dir=destination.parent,
                )
            )
            backup.rmdir()
            destination.rename(backup)
        try:
            stage.rename(destination)
        except OSError:
            if backup is not None:
                backup.rename(destination)
            raise
        stage = None
        if backup is not None:
            shutil.rmtree(backup)
        LOGGER.info("Converted %s to %s", source, destination / "robot.xml")
        return ConversionResult(
            destination / "robot.xml",
            destination / "robot.meta.json",
            metadata,
            tuple(diagnostics),
        )
    finally:
        if stage is not None:
            shutil.rmtree(stage)
        lock.close()
        lock_path.unlink()

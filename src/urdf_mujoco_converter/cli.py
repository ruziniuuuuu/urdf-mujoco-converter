"""Thin command-line entry point for the public conversion API."""

import argparse
import logging
from pathlib import Path

from ._common import ConversionError
from ._convert import convert


def main() -> int:
    """Run conversion, sending diagnostics to stderr and the result path to stdout."""
    parser = argparse.ArgumentParser(
        description="Convert expanded URDF to validated MJCF."
    )
    parser.add_argument("urdf", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--config",
        type=Path,
        action="append",
        help="Native MJCF XML fragment; repeat to compose files",
    )
    parser.add_argument(
        "--package", action="append", default=[], metavar="NAME=PATH"
    )
    parser.add_argument("--allow-convex-hull", action="store_true")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    packages = {}
    for item in arguments.package:
        name, separator, path = item.partition("=")
        if not separator or not name or not path or name in packages:
            parser.error("--package requires a unique NAME=PATH")
        packages[name] = path
    try:
        result = convert(
            arguments.urdf,
            arguments.output,
            config=arguments.config,
            packages=packages,
            allow_convex_hull=arguments.allow_convex_hull,
        )
    except (ConversionError, OSError) as exc:
        logging.getLogger("urdf_mujoco_converter").error("%s", exc)
        return 1
    print(result.mjcf_path)
    return 0

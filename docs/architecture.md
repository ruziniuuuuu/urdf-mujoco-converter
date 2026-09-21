# Architecture

The public surface is `convert(...) -> ConversionResult`, `ConversionError` and
`Diagnostic` and `MjcfConfig`. The CLI only parses arguments, configures logging and calls that
function. Internal XML trees and implementation classes are private.

```text
expanded URDF + optional scoped native XML fragments
  -> validate graph, supported joints and mimic references
  -> resolve local assets and export geometry/material parts
  -> emit MJCF and source-joint metadata in a sibling staging directory
  -> compose XML, resolve resources and enforce component ownership
  -> compile with MuJoCo and verify source geometry/physics are unchanged
  -> resolve equivalent native position damping to explicit kv
  -> replace the directory owned by this source URDF
```

| Module | Responsibility |
| --- | --- |
| `_convert.py` | Public operation, ownership checks, staging, compilation, publication |
| `_urdf.py` | URDF graph and mimic validation |
| `_mjcf.py` | Coordinates, inertials, joints, geometry bindings, metadata |
| `_mesh.py` | Resource resolution, scene transforms, material partitions, portable files |
| `_config.py` | Native XML composition, scoped names, references and resource closure |
| `_validation.py` | Native compilation, source invariants and actuator diagnostics |
| `_common.py` | Results, diagnostics and numeric/XML helpers |
| `cli.py` | Command-line arguments and exit status |

ElementTree is the source and destination representation. There is no second
robot IR, backend adapter hierarchy, plugin registry or configurable stage graph.
Per-conversion mesh/material caches belong to the exporter instance and cannot
leak across conversions. Adding another supported mesh format should extend this
boundary with representative tests, not add another conversion pipeline.

MuJoCo is a required validator. Newton and OpenUSD are optional integration tools
in separate environments, because their tested MuJoCo requirements differ.
`tools/check_newton.py` exercises the checked-in mimic example through both
import paths. It does not become a runtime dependency.

Use Google-style Python docstrings and typed interfaces. Run `just check` for
lint, formatting and behavioral tests, and `just build` for distribution artifacts.
Tests exercise `convert()` and compiled MuJoCo behavior. Asset-specific integration
results belong in the compatibility document; do not hardcode Galbot paths or
physical corrections into the converter.

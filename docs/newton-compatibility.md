# Newton and MuJoCo USD compatibility

Verified on 2026-09-20. This document records upstream constraints, bounded
compatibility probes and checks of this library’s generated output. The public
scope is specified in [conversion.md](conversion.md).

## Confirmed joint scope

The user has narrowed the supported URDF joint types to `fixed`, `revolute`,
`continuous`, and `prismatic`. Reject `planar` and `floating` explicitly; do not
warn and continue or silently substitute a different joint representation.
Downstream root fixation or motion remains the caller's responsibility.

Mimic is required functionality, including negative multipliers, nonzero offsets,
and valid chains. A missing or ignored mimic relationship is a compatibility
failure even when MJCF compilation or Newton import otherwise succeeds.

## Intended integration

Emit standard MJCF that is verified against a specific downstream version tuple:

```text
URDF + native MJCF XML configuration
  -> robot.xml + meshes/ + textures/ + robot.meta.json
  -> official mujoco-usd-converter
  -> USD: UsdPhysics + Newton schemas + MjcPhysics
  -> Newton ModelBuilder.add_usd
  -> Newton SolverMuJoCo
```

`MjcPhysics` is a USD schema for MuJoCo-specific properties. It is not a separate
MJCF dialect that this library should invent. The official converter reads MJCF
through `mujoco.MjSpec` and authors the USD schemas. Keep USD generation downstream;
do not add a second asset writer or require OpenUSD in the core converter.
[Converter overview][overview] [Conversion entry point][convert]

Newton's `add_mjcf` is a separate importer into Newton's model representation.
Likewise, `SolverMuJoCo` operates on an already-imported Newton model; selecting it
cannot recover joints or constraints lost during import. Successful MJCF
compilation and successful USD export are necessary but insufficient acceptance
conditions. Other Newton solvers do not necessarily implement MuJoCo contact and
constraint semantics. [Newton MuJoCo integration][newton-mjc]

## Version evidence

| Component | Inspected revision | Relevant dependency declarations |
| --- | --- | --- |
| Official USD converter, version 0.5.0 | `657158f1cbf83702ab7017a8555b1977da6ef677` | Python `>=3.10,<3.13`; MuJoCo `>=3.11.0,<3.12`; Newton USD schemas `>=0.4.0` |
| Current upstream Newton | `49634863ec0c4d8d9b77a246d9d214cd30d19d6d` | MuJoCo and MuJoCo-Warp `~=3.12.0` |
| Existing local Newton used for runtime probes | `3e37cf7c17d806399d30ae242159ffa525f15ff1` | Installed runtime: MuJoCo 3.8.1, Newton USD schemas 0.3.1, USD 26.3; package reports `1.5.0.dev0` |

Sources: [converter manifest][converter-deps], [Newton manifest][newton-deps].
The local Newton environment is not synchronized with its source manifest, so its
results must not be described as tests of current upstream Newton. A development
version string alone is also insufficient to identify a compatible importer.

The two current upstream MuJoCo requirements do not intersect. Use separate,
locked `uv` environments for USD conversion and Newton simulation, passing USD
files between them. Python 3.12 is a reasonable initial integration environment.
Record revisions and resolved schema versions, not just broad package ranges.
These are constraints observed at the research date, not permanent version pins.

## Mesh and material output constraints

- Normalize input OBJ/STL/GLB to external OBJ or STL files referenced by MJCF.
  The official exporter handles these two file types; fileless inline mesh
  topology is rejected. GLB support in our input layer does not imply passing GLB
  directly into this downstream exporter. [Mesh importer][mesh]
- Each emitted OBJ must contain one shape. The exporter warns and converts only
  the first shape in an OBJ with multiple shapes. Split multi-material visual
  data into separately referenced mesh/geoms with explicit MJCF materials, while
  preserving their transforms and UVs. [OBJ conversion][obj]
- Use ordinary 2D PNG file textures and verify diffuse texture/UV preservation.
  The exporter does not promise all texture layers or full source PBR fidelity.
  The converter now writes core GLB PBR layers, but preservation through the
  downstream USD/Newton path is not covered by the Filament check.
  [Known limitations][limits]
- Give texture files unique basenames: the official exporter copies them into
  one texture directory using their basenames. [Texture conversion][textures]
- Do not depend on OBJ/MTL material discovery to populate MJCF materials: material
  assets and geom bindings must be explicit in the MJCF.
- Keep all referenced files local and relative. Validate resource closure after
  both MJCF export and USD conversion.

## Physics, schemas, and import setup

The current exporter authors standard mass/COM/principal inertia, and preserves
explicit full inertia through `NewtonMassAPI`. It authors `NewtonJointAPI`
alongside `MjcJointAPI`, including armature, damping and friction. Angular gains
have different per-degree/per-radian conventions in Newton USD and MJCF; leave
MJCF in SI/radians and let the verified exporter perform schema conversions.
[Body conversion][bodies] [Joint conversion][joints]

Native `solref`, `solimp` and `solreflimit` require MuJoCo-aware import. Generic
Newton stiffness/damping are not interchangeable with MuJoCo's normalized
constraint parameters. The current exporter deliberately does not bake joint
limit gains from `solreflimit`; the raw MuJoCo values remain authoritative for
SolverMuJoCo. Contact gain approximations also do not establish identical dynamics
across solvers. [Joint conversion][joints] [Contact conversion][geoms]

The current upstream Newton documentation prescribes both attribute registration
and explicit schema resolvers:

```python
import newton
from newton.solvers import SolverMuJoCo
from newton.usd import SchemaResolverMjc, SchemaResolverNewton

builder = newton.ModelBuilder()
SolverMuJoCo.register_custom_attributes(builder)
builder.add_usd(
    "robot.usda",
    schema_resolvers=[SchemaResolverMjc(), SchemaResolverNewton()],
    collapse_fixed_joints=False,
)
model = builder.finalize()
```

This is a downstream integration example, not a new dependency or runtime policy
for our converter. Register attributes before adding model content. Registration
alone does not perform every mapping into built-in Newton properties; the resolver
list matters. Disabling fixed-joint collapse preserves the intended link/frame
identity. [Official import recipe][newton-mjc] [USD importer][import-usd]

`robot.meta.json` remains our source-limit and URDF-to-MJCF mapping sidecar. Neither
the official USD converter nor Newton automatically consumes it. Its names are
not a promise of final Newton joint names or state indices: Newton uses
hierarchical labels and can merge scalar MJCF joints into D6 joints.
[Conversion entry point][convert] [MJCF importer][import-mjcf]

## Collision and mimic restrictions

Basic visual geoms with `contype=0` and `conaffinity=0` are recognized as visual
only. General bitmask filtering and contact-pair overrides are listed as
unsupported by the official USD converter. Keep the agreed explicit body-pair
exclusions and test their USD/Importer result; do not expose an unrestricted
collision-mask or contact-pair override while claiming downstream compatibility.
[Known limitations][limits] [Geom classification][geoms]

Linear URDF mimic maps to MJCF joint equality with the follower as `joint1`, the
leader as `joint2`, and `polycoef="offset multiplier 0 0 0"` for zero joint
references. The current exporter authors `NewtonMimicAPI` plus MuJoCo equality
solver attributes. Angular offsets are converted to degrees in the Newton schema.
Current Newton reads this representation and retains fallback support for older
aliases. Negative multipliers, nonzero offsets and chains need explicit tests.
[Equality conversion][equalities] [Newton mimic parsing][newton-mimic]

## Critical exception: internal floating joints

The previously proposed same-body `3 slide + ball` mapping is valid MuJoCo, but is not currently
safe to promise as Newton-native:

- The current upstream direct MJCF importer selects its ball-joint branch without
  incorporating preceding slide axes. Local execution fails while registering
  six-DOF attributes against the resulting three-DOF joint.
- The current upstream USD joint merger accepts revolute and prismatic joints,
  not a spherical joint combined with slides. Local USD import explicitly fails
  for this combination.
- The official converter nevertheless exports this model successfully as three
  USD prismatic joints and one spherical joint between the same two bodies.

Sources: [MJCF ball selection][ball-select], [MJCF ball construction][ball-build],
[USD mergeable joint types][usd-merge].

Planar `2 slide + hinge` can become a Newton D6 joint and passes the local mobility
probes. Emit common joint anchors and verify finite-pose transformations as well
as DOF counts. Native world-root `freejoint` is a different case; it cannot replace
an arbitrary internal floating joint without reconsidering hierarchy and state
semantics.

Do not silently use three Euler hinges, invent positive masses for helper bodies,
or drop translational DOFs to hide this limitation. Following this investigation,
the user chose to reject both planar and floating URDF joints in this library.
The probes remain useful evidence for that scope decision, not supported output
representations.

## Initial probes against the older local Newton

Export environment: Python 3.12, MuJoCo 3.11.0, official converter 0.5.0 at the
revision above, Newton USD schemas 0.4.0, usd-exchange 2.2.2 / USD 25.05. Installed
and run with `uv`; no existing project environments were modified.

Import environment: the existing local Newton revision and installed versions
listed above. Used both resolvers, registered MuJoCo attributes, preserved fixed
joints, and finalized successful imports on CPU.

| Probe | MuJoCo compilation / official USD export | Existing local Newton USD import |
| --- | --- | --- |
| Planar: two slides + hinge | Passed; `nq=3`, `nv=3`; USD has mobility-enabled articulation | Passed and finalized; 3 position coordinates and 3 velocity DOFs |
| Internal floating: three slides + ball | Passed; `nq=7`, `nv=6`; all four USD joints exported | Failed: spherical joint cannot merge into D6 with the slides |
| Scalar joints + nonzero-offset, negative-multiplier mimic + fixed TCP | Passed; equality and joint schemas authored | Finalized and retained TCP, damping about 0.3, armature 0.1, friction 0.2; **mimic was lost**, with a missing `mjc:target` warning |

The last result demonstrates an incompatible exporter/importer version pair,
not a proven bug in the latest upstream Newton: the older local importer expects
schema aliases superseded by converter 0.4+. Current upstream source handles the
new representation. Treat lost-constraint warnings as integration failures even
when import returns successfully.

Fixtures and detailed local evidence are in `/tmp/mjcf-newton-probes/`, including
`probe.py`, `results.json` and `local-newton-results.json`. These initial probes
only executed the older local Newton. The follow-up below executes the current
upstream revision with a fresh, matching environment.

## Current upstream mimic verification

Executed Newton revision `49634863ec0c4d8d9b77a246d9d214cd30d19d6d` in a separate
Python 3.12 `uv` project, without changing the user's existing environments:

| Package | Resolved version |
| --- | --- |
| Newton | 1.7.0.dev0 at the revision above |
| MuJoCo / MuJoCo-Warp | 3.12.0 / 3.12.0 |
| Newton USD schemas | 0.5.0 |
| USD core | 26.8 |
| Warp | 1.17.0 |

USD fixtures were generated separately by official converter 0.5.0, MuJoCo 3.11.0
and Newton USD schemas 0.4.0. Each fixture was imported through both `add_mjcf`
and `add_usd`, with MuJoCo attributes registered and both USD resolvers enabled.

All five cases passed on both routes (10 checks):

| Case | Authored relationships | Maximum position residual | Maximum position difference from native MuJoCo |
| --- | --- | --- | --- |
| Hinge, negative multiplier and offset | `follower = 0.2 - 0.5 * leader` | 2.79e-7 rad | 2.69e-7 rad |
| Slide, negative multiplier and offset | `follower = 0.04 - 0.7 * leader` | 9.90e-8 m | 1.82e-7 m |
| Two-edge hinge chain | `middle = 0.2 - 0.5 * leader`; `follower = -0.1 + 1.25 * middle` | 5.32e-7 rad | 1.16e-7 rad |
| Two-edge slide chain | `middle = 0.04 - 0.7 * leader`; `follower = 0.02 + 0.4 * middle` | 8.11e-8 m | 1.88e-7 m |
| Hinge, positive multiplier and negative offset | `follower = -0.3 + 1.5 * leader` | 3.29e-7 rad | 2.08e-7 rad |

For these fixtures, the two import routes produced identical sampled Newton
trajectories and residual metrics. The native baseline used the original MJCF
with MuJoCo 3.12.0, matching initial conditions, forces, timestep, integrator and
iteration count.

Checks covered:

- Expected equality count, follower/leader identities, enabled state, offsets,
  multipliers and zero higher polynomial terms after backend reconstruction.
- Authored `solref="0.005 1"` and `solimp="0.99 0.999 0.001 0.5 2"` retained;
  coefficient and parameter comparisons used absolute tolerance 2e-7.
- Joint damping 0.3, armature 0.1 and frictionloss 0.02 retained.
- Actual Newton state/control synchronization via CPU `SolverMuJoCo.step`, not
  only direct stepping of the reconstructed MuJoCo model.
- 1,000 steps at 0.001 s per case and route, zero gravity, disabled contacts,
  `implicitfast`, 100 solver iterations. Leader force/torque was
  `0.1 + 0.05 * sin(2*pi*t)`; every leader moved by more than 0.001 m or rad.
- Finite states, no Python warnings, no MuJoCo numerical warnings. Position
  residuals stayed below the declared 1e-4 m/rad threshold; differences from the
  native trajectory stayed below 2e-4 m/rad.

The previous missing-`mjc:target` / lost-mimic problem did not recur. The current
importer reads `newton:mimicJoint` and converts angular offsets back to radians.
The results support keeping mimic as required functionality, including valid
chains, with a tested version tuple.

One implementation detail matters for testing: current imported MJCF equality
and USD `MjcEqualityJointAPI` use preserved MuJoCo equality rows plus the legacy
`constraint_mimic_*` representation. An empty newer `joint_mimic_*` array alone
does not mean the imported constraint was lost. Although the public
`set_joint_mimic` API rejects chains, these equality import paths retained and
simulated both chain edges in the probes. Preserve this import representation;
do not replace it with an untested API shortcut.
[Equality import helper][mimic-helper] [Joint-owned mimic API][joint-mimic-api]

Reproduction artifacts are in `/tmp/newton-mimic-check-20260920/`:
`pyproject.toml`, `uv.lock`, `check_mimic.py`, `check.log`, and `results.json`.
Fixture generation is `/tmp/mjcf-newton-probes/build_mimic_cases.py`; the generated
MJCF/USD inputs are in `/tmp/mjcf-newton-probes/mimic_cases/`.

This is a bounded CPU, zero-contact integration test. It does not validate the
whole Galbot robot, loaded gripper contact behavior, the Warp GPU backend, other
Newton solvers, or an unrestricted set of input models. These initial probes use hand-authored
MJCF fixtures. Checks of the implemented converter’s output are recorded below.

## Implemented converter checks (2026-09-20)

The library now generates the checked-in `examples/mimic.urdf` with
`examples/physics.xml`. `tools/check_newton.py` verifies the generated MJCF and
its official USD export using the upstream Newton/schema revisions above.
Both routes preserved the two mimic equalities, negative multiplier, offsets,
chain, damping, armature, frictionloss and equality solver parameters.

For 1,000 CPU steps of 0.001 s with driven leader effort and contacts disabled,
both routes had maximum position mimic residual **4.73e-7 rad** and maximum
position difference from native MuJoCo **1.53e-7 rad**, with no import/physics
warnings. This is a numeric tolerance check, not exact kinematic coupling.

A freshly bundled current Galbot model
`galbot_g3-v2_2_0-A-B12`, standard visual, convex-hull collision and omni chassis,
also passed conversion, MuJoCo compilation, official USD export and both Newton
imports plus CPU SolverMuJoCo construction. All 123 zero-pose link frames and
105 scalar joint axes matched the source URDF within 1e-10. Both USD exports
had no unresolved asset dependencies:

| Quantity | Result |
| --- | --- |
| Source links / retained MJCF bodies | 123 / 123 |
| Scalar joints / DOFs | 105 / 105 |
| Geoms / mesh assets / textures | 317 / 228 / 15 |
| Source / MJCF total mass | 96.2688498436255 kg / 96.26884984362549 kg |
| Newton bodies / DOFs (both routes) | 123 / 105 |
| Newton total mass (both routes) | 96.2688491679728 kg (float32 conversion) |

Strict collision mode correctly rejects this asset: 17 source collision files
are nonconvex despite their directory naming. The successful integration run
explicitly enabled convex hull approximation; it did not modify source assets.
One GLB triangle required surface-preserving subdivision. PBR approximation was
reported for 27 source GLBs. This full-robot check does **not** claim calibrated
contact dynamics, actuator behavior or GPU simulation.

Local evidence is under `/tmp/urdf-mujoco-implementation/`: `galbot-hull.log`,
`usd-final.log`, `newton-final.log`, `galbot-newton-results.json`, and generated
MJCF/USD directories. Temporary artifacts are not distributed with the library.
The synthetic regression and integration checker are checked in.

### Reproduce the mimic integration

Run from this repository. Use separate environments: official USD exporter 0.5.0
requires MuJoCo `<3.12`; tested upstream Newton uses MuJoCo `~=3.12.0`.

```bash
uv run urdf-mujoco-converter examples/mimic.urdf /tmp/mimic-check \
  --config examples/physics.xml

uv venv --python 3.12 /tmp/mimic-usd-env
uv pip install --python /tmp/mimic-usd-env/bin/python \
  'mujoco-usd-converter @ git+https://github.com/newton-physics/mujoco-usd-converter.git@657158f1cbf83702ab7017a8555b1977da6ef677' \
  'newton-usd-schemas==0.4.0' 'usd-exchange==2.2.2'
uv run --no-project --python /tmp/mimic-usd-env/bin/python python -c \
  'from mujoco_usd_converter import Converter; Converter(scene=False).convert("/tmp/mimic-check/robot.xml", "/tmp/mimic-check-usd")'

uv venv --python 3.12 /tmp/mimic-newton-env
uv pip install --python /tmp/mimic-newton-env/bin/python \
  'newton[sim] @ git+https://github.com/newton-physics/newton.git@49634863ec0c4d8d9b77a246d9d214cd30d19d6d' \
  'newton-usd-schemas==0.5.0' 'usd-core==26.8' trimesh scipy pillow
uv run --no-project --python /tmp/mimic-newton-env/bin/python \
  python tools/check_newton.py /tmp/mimic-check/robot.xml \
  /tmp/mimic-check-usd/mimic_example.usda
```

The commands pin the downstream source revisions and schema versions. The local
probes additionally retained resolved `uv.lock` files; package resolution of other
transitive dependencies can evolve. Mesh-based Newton imports require `trimesh`
and its mesh-processing dependencies in addition to the scalar mimic environment.

## Extending integration coverage

1. Compile MJCF and verify geometry, inertia, mobility and source-limit metadata.
2. Run the official USD converter and verify resource closure and expected schemas.
3. Import with a pinned Newton revision and schema tuple; verify mass/COM/inertia,
   fixed frames, joint mobility, mimic relationships and physical parameter values.
4. For the supported subset, exercise Newton SolverMuJoCo and check kinematics,
   equality residuals and representative contacts within documented tolerances.

The minimal library keeps one URDF conversion path. USD/Newton are optional
integration-test environments, not mandatory runtime dependencies. Maintain a
tested compatibility matrix and fail its tests on dropped physics semantics.
Support for other Newton solver families needs separate acceptance criteria.

## Implementation constraints confirmed by the user

- Minimal but robust: small explicit interfaces, meaningful validation, no
  speculative plugin framework or parallel conversion implementations.
- Follow the Google Python Style Guide, including Google-style docstrings and
  type annotations on public interfaces.
- Use `uv` by default for environment creation, dependency management and commands;
  keep resolved development/integration environments reproducible with lockfiles.
- Explain supported mappings, units, naming, overrides, diagnostics and downstream
  limitations in maintained documentation.

[overview]: https://github.com/newton-physics/mujoco-usd-converter/blob/657158f1cbf83702ab7017a8555b1977da6ef677/README.md
[convert]: https://github.com/newton-physics/mujoco-usd-converter/blob/657158f1cbf83702ab7017a8555b1977da6ef677/mujoco_usd_converter/_impl/convert.py
[converter-deps]: https://github.com/newton-physics/mujoco-usd-converter/blob/657158f1cbf83702ab7017a8555b1977da6ef677/pyproject.toml
[newton-deps]: https://github.com/newton-physics/newton/blob/49634863ec0c4d8d9b77a246d9d214cd30d19d6d/pyproject.toml#L39
[mesh]: https://github.com/newton-physics/mujoco-usd-converter/blob/657158f1cbf83702ab7017a8555b1977da6ef677/mujoco_usd_converter/_impl/mesh.py#L49
[obj]: https://github.com/newton-physics/mujoco-usd-converter/blob/657158f1cbf83702ab7017a8555b1977da6ef677/mujoco_usd_converter/_impl/mesh.py#L96
[textures]: https://github.com/newton-physics/mujoco-usd-converter/blob/657158f1cbf83702ab7017a8555b1977da6ef677/mujoco_usd_converter/_impl/material.py#L102
[limits]: https://github.com/newton-physics/mujoco-usd-converter/blob/657158f1cbf83702ab7017a8555b1977da6ef677/CHANGELOG.md#known-limitations
[bodies]: https://github.com/newton-physics/mujoco-usd-converter/blob/657158f1cbf83702ab7017a8555b1977da6ef677/mujoco_usd_converter/_impl/body.py
[joints]: https://github.com/newton-physics/mujoco-usd-converter/blob/657158f1cbf83702ab7017a8555b1977da6ef677/mujoco_usd_converter/_impl/joint.py#L73
[geoms]: https://github.com/newton-physics/mujoco-usd-converter/blob/657158f1cbf83702ab7017a8555b1977da6ef677/mujoco_usd_converter/_impl/geom.py#L282
[equalities]: https://github.com/newton-physics/mujoco-usd-converter/blob/657158f1cbf83702ab7017a8555b1977da6ef677/mujoco_usd_converter/_impl/equality.py#L157
[newton-mjc]: https://github.com/newton-physics/newton/blob/49634863ec0c4d8d9b77a246d9d214cd30d19d6d/docs/solvers/mujoco.rst#L800
[import-mjcf]: https://github.com/newton-physics/newton/blob/49634863ec0c4d8d9b77a246d9d214cd30d19d6d/newton/_src/utils/import_mjcf.py
[import-usd]: https://github.com/newton-physics/newton/blob/49634863ec0c4d8d9b77a246d9d214cd30d19d6d/newton/_src/utils/import_usd.py
[newton-mimic]: https://github.com/newton-physics/newton/blob/49634863ec0c4d8d9b77a246d9d214cd30d19d6d/newton/_src/utils/import_usd.py#L4957
[ball-select]: https://github.com/newton-physics/newton/blob/49634863ec0c4d8d9b77a246d9d214cd30d19d6d/newton/_src/utils/import_mjcf.py#L1980
[ball-build]: https://github.com/newton-physics/newton/blob/49634863ec0c4d8d9b77a246d9d214cd30d19d6d/newton/_src/utils/import_mjcf.py#L2224
[usd-merge]: https://github.com/newton-physics/newton/blob/49634863ec0c4d8d9b77a246d9d214cd30d19d6d/newton/_src/utils/import_usd.py#L2387
[mimic-helper]: https://github.com/newton-physics/newton/blob/49634863ec0c4d8d9b77a246d9d214cd30d19d6d/newton/_src/solvers/mujoco/utils.py#L159
[joint-mimic-api]: https://github.com/newton-physics/newton/blob/49634863ec0c4d8d9b77a246d9d214cd30d19d6d/newton/_src/sim/builder.py#L6234

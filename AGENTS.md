# Development rules

- Keep one URDF-to-MJCF conversion path and a small public Python interface.
- Follow Google Python Style Guide; use Google-style docstrings and type annotations.
- Use `uv` for environments, dependencies, tests, lint and builds.
- Keep physics explicit. Never invent inertials or silently drop articulation.
- Reject planar/floating URDF joints. Preserve scalar mimic, including valid chains.
- Keep scenes, root motion and controllers downstream. Accept explicitly authored native actuator XML; never choose drive gains or rewrite source geometry/inertials.
- Keep USD/Newton dependencies in separate integration environments.
- Run `just check` before handing off code changes.
- Do not commit or publish without user authorization.

# Publishing

Releases use a version in `pyproject.toml` and a matching Git tag, such as `v0.1.0`.
Run `just check` and `uv build`, then test the built wheel's CLI in an isolated
environment before tagging. Never replace an already published version.

The `Publish` workflow tests, builds and uploads the wheel and source distribution
using PyPI Trusted Publishing. Configure the following publisher on PyPI (a pending
publisher for the first release):

| Field | Value |
| --- | --- |
| PyPI project | `urdf-mujoco-converter` |
| GitHub owner | `ruziniuuuuu` |
| Repository | `urdf-mujoco-converter` |
| Workflow filename | `publish.yml` |
| Environment | `pypi` |

Push the version tag after configuring the publisher. The workflow can also be
dispatched on that tag. GitHub grants a short-lived publishing credential; no
long-lived PyPI token is stored in the repository.

For an authorized manual release, set `UV_PUBLISH_TOKEN` in the process environment
and run `uv publish dist/*`. Do not put credentials in source files or command
arguments. Confirm the public PyPI version and install it from PyPI before
announcing the release as available.

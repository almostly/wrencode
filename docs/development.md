# Development and releases

[Back to the README](../README.md)

[Developing](#developing) · [Releasing](#releasing)

## Developing

The core runs on Python 3.9 or later without dependencies. Use Python 3.12 or
later for the locked development tools. Node.js and npm are needed to exercise
embedded PGlite; the optional Monty sandbox needs Python 3.10 or later.

```bash
uv sync --locked --python 3.12 --extra sandbox --extra history --extra agent-sdk --extra encryption
uv run --frozen prek install --hook-type pre-commit --hook-type commit-msg
uv run --frozen prek run --all-files
uv run --frozen python -m unittest discover -s tests -t .
```

The hooks run Ruff, pydocstyle, a check for missing package docstrings (including
private and nested functions), and `ty check src`. Tests remain stdlib unittest;
they can also run without an install:

```bash
python3 -m unittest discover -s tests -t .
```

CI tests the dependency-free core on Python 3.9, 3.10, 3.12 and 3.14. A separate
Python 3.12 job installs the locked history, sandbox, Agent SDK and encryption extras and sets
`WRENCODE_REQUIRE_EXTRAS=1`: missing dependencies or a PGlite startup failure
fail that job instead of skipping the feature. Run the same check locally with:

```bash
WRENCODE_REQUIRE_EXTRAS=1 uv run --frozen python -m unittest discover -s tests -t .
```

There are no `# noqa` markers: a rule the design contradicts is turned off in
`pyproject.toml` with its reason, and a test keeps it that way. After changing
dependencies, run `uv lock` and include the updated lockfile.

## Releasing

Use the same commit format as oblako and pgsesame: `Area(+|~|-): description`.
`+` adds behavior, `~` changes or fixes it, and `-` removes it. For example:

```text
MCP(~): connect servers on Python 3.9
Tools(+): support a new read-only tool
Docs(~): explain local server configuration
```

Commitizen manages the version and changelog. Future tags use `v0.x.y`; existing
bare version tags and their changelog entries are retained.

```bash
uv run --frozen cz changelog --dry-run
uv run --frozen cz bump --check-consistency
git push origin main
git push origin v0.3.5             # use the exact tag printed by cz bump
```

`cz bump` creates a commit and tag. Push the exact tag it reports; the tag above is an example.

Both release workflows run the test workflow first. PyPI builds must match the
version tag and pass `twine check --strict`. Binary builds use locked build tools,
check the executable's version and publish checksums; the GitHub release is
updated only after all four platform builds succeed. Pull requests also build
all four binaries as downloadable CI artifacts, without publishing a release.
The built executable must complete a native-tool round trip with encrypted
notes; CI also installs the built wheel into a fresh environment. Actions are
pinned to commits and Dependabot proposes updates.

Publishing uses PyPI trusted publishing. Before the first release with this
workflow, configure a publisher for owner `almostly`, repository `wrencode`,
workflow `publish-pypi.yml`, environment `pypi` on PyPI. Configure the equivalent
publisher with environment `testpypi` on TestPyPI to use that target. The workflow
does not use the former `PYPI_API_TOKEN` or `TEST_PYPI_API_TOKEN` secrets. See
[PyPI's setup guide](https://docs.pypi.org/trusted-publishers/adding-a-publisher/).

### A failed publish after green tests

`invalid-publisher` means the index could not match the workflow's OIDC claims
to a registered publisher. Tests and package builds can all be green while
this final account-level check fails. Configure the matching index account:

| Field | TestPyPI | PyPI |
| --- | --- | --- |
| Project | `wrencode` | `wrencode` |
| GitHub owner | `almostly` | `almostly` |
| Repository | `wrencode` | `wrencode` |
| Workflow filename | `publish-pypi.yml` | `publish-pypi.yml` |
| Environment | `testpypi` | `pypi` |

For an existing project, open its Publishing settings on
[TestPyPI](https://test.pypi.org/manage/project/wrencode/settings/publishing/)
or [PyPI](https://pypi.org/manage/project/wrencode/settings/publishing/).
If the project does not exist on that index, register a
[pending publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
in the account instead. Use the filename alone, not the workflow path or display
name. TestPyPI and PyPI registrations are separate.

After the registration matches, retry the failed publishing job. Do not retry
unchanged configuration repeatedly or suppress the failure: a GitHub release
with downloadable assets does not establish package-index publication.
See [PyPI's error reference](https://docs.pypi.org/trusted-publishers/troubleshooting/)
for other publishing errors.

A manual `build-and-release` run defaults to artifacts only. To publish, set
`publish` to true and supply the matching version tag on the intended commit. Then run `publish-pypi` **on that tag** with target
`pypi`: GitHub does not trigger a second workflow for a tag created by a workflow.
A manual TestPyPI build can use a branch; production publishing requires a tag.
Prerelease tags such as `v0.4.0-rc1` publish to TestPyPI by default, and their
GitHub releases are marked prereleases without replacing the stable latest
release. An explicit manual `pypi` target can publish a prerelease to PyPI.

This publishes release assets:

- `wrencode-linux-x64`
- `wrencode-macos-x64`
- `wrencode-macos-arm64`
- `wrencode-windows-x64.exe`

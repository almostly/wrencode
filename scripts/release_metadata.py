"""Validate a requested tag and expose consistent version metadata to CI."""

import os
import pathlib

from packaging.version import Version

from wrencode import __version__

requested = os.environ.get("REQUESTED_TAG", "")
if os.environ.get("PUBLISH_REQUESTED") == "true" and not requested:
    raise SystemExit("publishing requires an explicit version tag")
if requested and requested.removeprefix("v") != __version__:
    raise SystemExit(f"tag does not match package version {__version__}")
fields = {
    "version": __version__,
    "tag": requested or f"v{__version__}",
    "prerelease": str(Version(__version__).is_prerelease).lower(),
}
with pathlib.Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
    output.write("".join(f"{key}={value}\n" for key, value in fields.items()))

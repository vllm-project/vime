#!/usr/bin/env bash
# Prerequisites: python -m pip install build twine
# Run in a clean checkout. Only the validated wheel goes into dist/.
set -euo pipefail
cd "$(dirname "$0")/.."

stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
python -m build --wheel --outdir "$stage"
python -m twine check --strict "$stage"/*.whl

# Check the installed layout without importing the training dependencies.
python - "$stage" <<'PY'
import sys
from pathlib import Path
from zipfile import ZipFile

wheel, = Path(sys.argv[1]).glob("vime-*-py3-none-any.whl")
with ZipFile(wheel) as archive:
    expected = {
        path.as_posix()
        for root in ("vime", "vime_plugins")
        for path in Path(root).rglob("*.py")
        if path.name != "setup.py"
    }
    missing = expected.difference(archive.namelist())
    if missing:
        sys.exit(f"Missing Python modules in {wheel.name}: {sorted(missing)}")
PY

mkdir -p dist
mv "$stage"/*.whl dist/

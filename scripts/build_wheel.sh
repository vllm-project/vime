#!/usr/bin/env bash
# Prerequisites: python -m pip install build twine
# Run in a clean checkout. Only the validated wheel goes into dist/.
set -euo pipefail
cd "$(dirname "$0")/.."

stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
python -m build --wheel --outdir "$stage"
shopt -s nullglob
wheels=("$stage"/*.whl)
if (( ${#wheels[@]} != 1 )) || [[ ${wheels[0]} != "$stage"/vime-*-py3-none-any.whl ]]; then
    printf 'Expected exactly one vime-*-py3-none-any.whl, found %s\n' "${wheels[*]:-none}" >&2
    exit 1
fi
wheel=${wheels[0]}
python -m twine check --strict "$wheel"

# Check the installed layout without importing the training dependencies.
python - "$wheel" <<'PY'
import sys
from pathlib import Path
from zipfile import ZipFile

wheel = Path(sys.argv[1])
int4_dir = Path("vime/backends/megatron_utils/kernels/int4_qat")
with ZipFile(wheel) as archive:
    expected = {
        path.as_posix()
        for root in ("vime", "vime_plugins")
        for path in Path(root).rglob("*.py")
        if not path.is_relative_to(int4_dir)
    }
    missing = expected.difference(archive.namelist())
    if missing:
        sys.exit(f"Missing Python modules in {wheel.name}: {sorted(missing)}")
PY

mkdir -p dist
mv "$wheel" dist/

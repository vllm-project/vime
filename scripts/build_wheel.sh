#!/usr/bin/env bash
# Prerequisites: python -m pip install build twine
# Run in a clean checkout. Only the validated wheel goes into dist/.
set -euo pipefail
cd "$(dirname "$0")/.."

rm -rf dist build .eggs ./*.egg-info .venv-wheel-smoke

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

python - "$wheel" <<'PY'
import sys
from pathlib import Path
from zipfile import ZipFile

wheel = Path(sys.argv[1])
readme = Path("README.md").read_text(encoding="utf-8")
with ZipFile(wheel) as archive:
    metas = [n for n in archive.namelist() if n.endswith(".dist-info/METADATA")]
    if len(metas) != 1:
        sys.exit(f"Expected exactly 1 METADATA in {wheel.name}, found {metas}")
    raw = archive.read(metas[0]).decode("utf-8")
raw = raw.replace("\r\n", "\n")
if "\n\n" not in raw:
    sys.exit("METADATA has no body")
headers, body = raw.split("\n\n", 1)


def norm(s):
    return s.replace("\r\n", "\n").strip()


if "text/markdown" not in headers:
    sys.exit("Description-Content-Type is not text/markdown")
if norm(body) != norm(readme):
    sys.exit(
        f"METADATA long_description does not match README.md "
        f"(metadata {len(norm(body))} chars, README {len(norm(readme))} chars)"
    )
print("METADATA long_description matches README.md")
PY

python -m venv "$stage/venv"
venv_py="$stage/venv/bin/python"
[[ -x "$venv_py" ]] || venv_py="$stage/venv/Scripts/python.exe"
"$venv_py" -m pip install --no-deps --quiet "$wheel"
(
    cd "$stage"
    "$venv_py" -c "import importlib.util; assert importlib.util.find_spec('vime') is not None; assert importlib.util.find_spec('vime_plugins') is not None; p = importlib.util.find_spec('vime').origin; print('vime:', p); assert 'site-packages' in p.replace(chr(92), '/').lower(), p"
)

mkdir -p dist
mv "$wheel" dist/

#!/usr/bin/env bash
# Prerequisites: pip install build twine
# Run in a clean checkout. Only the validated wheel goes into dist/.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
"$PYTHON" -m build --wheel --outdir "$stage"

shopt -s nullglob
wheels=("$stage"/*.whl)
if (( ${#wheels[@]} != 1 )) || [[ ${wheels[0]} != "$stage"/vime-*-py3-none-any.whl ]]; then
    printf 'Expected exactly one vime-*-py3-none-any.whl, found %s\n' "${wheels[*]:-none}" >&2
    exit 1
fi
wheel=${wheels[0]}
"$PYTHON" -m twine check --strict "$wheel"

"$PYTHON" - "$wheel" <<'PY'
import email
import re
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

wheel = Path(sys.argv[1])
int4 = "vime/backends/megatron_utils/kernels/int4_qat/"
tracked = subprocess.check_output(
    ["git", "ls-files", "-z", "--", "vime", "vime_plugins", "train.py", "scripts/models", "tools"],
    text=True,
).split("\0")
expected = {
    p
    for p in tracked
    if p and not p.startswith(int4) and (p == "train.py" or p.endswith(".py") or (p.startswith("scripts/models/") and p.endswith(".sh")))
}

with ZipFile(wheel) as z:
    names = {n for n in z.namelist() if not n.endswith("/")}
    dist_info = {n.split("/", 1)[0] for n in names if ".dist-info/" in n}
    actual = {n for n in names if n.split("/", 1)[0] not in dist_info}
    assert expected == actual, f"wheel content mismatch: {sorted(expected ^ actual)}"
    assert not any(n.startswith(int4) for n in names), "int4_qat must not be packaged"
    assert all(b"\r" not in z.read(n) for n in expected if n.endswith(".sh")), "CRLF in script"
    raw = z.read(next(n for n in names if n.endswith(".dist-info/METADATA"))).decode("utf-8").replace("\r\n", "\n")

headers, body = raw.split("\n\n", 1)
assert "text/markdown" in headers, "Description-Content-Type is not text/markdown"
assert not re.search(r"\]\(\s*<?(?!#|https?://|/|//|mailto:)", body), "relative link in long_description"
message = email.message_from_string(raw)
requires = message.get_all("Requires-Dist") or []
assert requires and all(re.search(r"extra\s*==\s*['\"]deps['\"]", req) for req in requires), requires
assert set(message.get_all("Provides-Extra") or []) == {"deps"}
print("Wheel content and metadata checks passed")
PY

"$PYTHON" -m venv "$stage/venv"
venv_py="$stage/venv/bin/python"
[[ -x "$venv_py" ]] || venv_py="$stage/venv/Scripts/python.exe"
(
    cd "$stage"
    PYTHONPATH= "$venv_py" -m pip install --quiet "$wheel"
    PYTHONPATH= "$venv_py" - <<'PY'
import importlib.util
from pathlib import Path

spec = importlib.util.find_spec("vime")
site_packages = Path(spec.origin).resolve().parent.parent
assert "site-packages" in site_packages.as_posix().lower(), site_packages
for rel in ("train.py", "scripts/models/qwen3-4B.sh", "tools/convert_hf_to_torch_dist.py", "tools/fp8_cast_bf16.py"):
    assert (site_packages / rel).is_file(), site_packages / rel
print("Wheel install check passed")
PY
)

mkdir -p dist
mv "$wheel" dist/

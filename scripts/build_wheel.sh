#!/usr/bin/env bash
# Prerequisites: pip install build twine
# Run in a clean checkout. Only the validated wheel goes into dist/.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -z "${PYTHON:-}" ]]; then
    if command -v python3 >/dev/null 2>&1 && python3 -c "" >/dev/null 2>&1; then
        PYTHON=python3
    else
        PYTHON=python
    fi
fi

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

# Check the wheel contents against tracked source files without importing training dependencies.
"$PYTHON" - "$wheel" <<'PY'
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

wheel = Path(sys.argv[1])
int4_dir = Path("vime/backends/megatron_utils/kernels/int4_qat")


def expected_tracked_files():
    try:
        output = subprocess.check_output(
            ["git", "ls-files", "-z", "--", "vime", "vime_plugins", "train.py", "scripts/models", "tools"],
            text=True,
        )
        candidates = [Path(name) for name in output.split("\0") if name]
    except (OSError, subprocess.CalledProcessError):
        candidates = [
            path
            for root in ("vime", "vime_plugins")
            for path in Path(root).rglob("*.py")
        ]
        candidates.extend(Path("scripts/models").rglob("*.sh"))
        candidates.extend(Path("tools").rglob("*.py"))
        if Path("train.py").is_file():
            candidates.append(Path("train.py"))

    expected = set()
    for path in candidates:
        posix = path.as_posix()
        if posix == "train.py":
            expected.add(posix)
        elif posix.startswith("scripts/models/") and path.suffix == ".sh":
            expected.add(posix)
        elif path.suffix == ".py" and (
            posix.startswith("vime/") or posix.startswith("vime_plugins/") or posix.startswith("tools/")
        ):
            if not path.is_relative_to(int4_dir):
                expected.add(posix)
    return expected


with ZipFile(wheel) as archive:
    names = {name for name in archive.namelist() if not name.endswith("/")}
    dist_info_dirs = {
        name.split("/", 1)[0]
        for name in names
        if "/" in name and name.split("/", 1)[0].endswith(".dist-info")
    }
    actual = {name for name in names if name.split("/", 1)[0] not in dist_info_dirs}

    expected = expected_tracked_files()
    missing = expected.difference(actual)
    unexpected = actual.difference(expected)
    if missing:
        sys.exit(f"Missing files in {wheel.name}: {sorted(missing)}")
    if unexpected:
        sys.exit(f"Unexpected files in {wheel.name}: {sorted(unexpected)}")
    if any(name.startswith("vime/backends/megatron_utils/kernels/int4_qat/") for name in names):
        sys.exit(f"Unexpected int4_qat files in {wheel.name}")
    for name in sorted(expected):
        if name.startswith("scripts/models/") and name.endswith(".sh") and b"\r" in archive.read(name):
            sys.exit(f"CRLF line endings detected in {name}; shell scripts must use LF")
print("Wheel contents match tracked files")
PY

"$PYTHON" - "$wheel" <<'PY'
import email
import re
import sys
from pathlib import Path
from zipfile import ZipFile

wheel = Path(sys.argv[1])
with ZipFile(wheel) as archive:
    metas = [n for n in archive.namelist() if n.endswith(".dist-info/METADATA")]
    if len(metas) != 1:
        sys.exit(f"Expected exactly 1 METADATA in {wheel.name}, found {metas}")
    raw = archive.read(metas[0]).decode("utf-8")
raw = raw.replace("\r\n", "\n")
if "\n\n" not in raw:
    sys.exit("METADATA has no body")
headers, body = raw.split("\n\n", 1)


def is_relative(target):
    value = target.strip()
    if value.startswith("<") and ">" in value:
        value = value[1 : value.index(">")]
    parts = value.split()
    if parts:
        value = parts[0]
    if not value or value.startswith(("#", "/", "//")):
        return False
    return not re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", value)


if "text/markdown" not in headers:
    sys.exit("Description-Content-Type is not text/markdown")
relative_links = []
for pattern in (
    r"\]\(\s*<?([^)>\s]+)",
    r"(?m)^\s*\[[^\]]+\]:\s*(\S+)",
    r"(?i)\b(?:src|href)\s*=\s*[\"']([^\"']+)[\"']",
):
    for match in re.finditer(pattern, body):
        if is_relative(match.group(1)):
            relative_links.append(match.group(0))
if relative_links:
    sys.exit(f"METADATA long_description still contains relative links: {relative_links}")

message = email.message_from_string(raw)
requires = message.get_all("Requires-Dist") or []
mandatory = [req for req in requires if not re.search(r"extra\s*==\s*['\"]deps['\"]", req)]
if mandatory:
    sys.exit(f"Mandatory dependencies found in METADATA: {mandatory}")
if not requires:
    sys.exit("No dependencies found under the 'deps' extra in METADATA")
extras = set(message.get_all("Provides-Extra") or [])
if extras != {"deps"}:
    sys.exit(f"Expected only the 'deps' extra in METADATA, found {sorted(extras)}")
print("METADATA long_description has no relative links and dependencies stay in the deps extra")
PY

"$PYTHON" -m venv "$stage/venv"
venv_py="$stage/venv/bin/python"
[[ -x "$venv_py" ]] || venv_py="$stage/venv/Scripts/python.exe"
(
    cd "$stage"
    PYTHONPATH= "$venv_py" -c "import importlib.metadata as m; print('\n'.join(sorted({d.metadata['Name'].lower().replace('_', '-') for d in m.distributions()})))" > venv_before.txt
    PYTHONPATH= "$venv_py" -m pip install --quiet "$wheel"
)
(
    cd "$stage"
    PYTHONPATH= "$venv_py" - <<'PY'
import importlib.metadata as metadata
import importlib.util
from pathlib import Path

vime_spec = importlib.util.find_spec("vime")
assert vime_spec is not None
assert importlib.util.find_spec("vime_plugins") is not None
train_spec = importlib.util.find_spec("train")
assert train_spec is not None and train_spec.origin
p = Path(vime_spec.origin).resolve()
print("vime:", p)
site_packages = p.parent.parent
assert "site-packages" in site_packages.as_posix().lower(), p
assert (site_packages / "train.py").is_file(), train_spec.origin
assert (site_packages / "scripts/models/qwen3-4B.sh").is_file(), site_packages

before = set(Path("venv_before.txt").read_text(encoding="utf-8").splitlines())
after = {
    distribution.metadata["Name"].lower().replace("_", "-")
    for distribution in metadata.distributions()
}
installed = after - before
if installed != {"vime"}:
    raise SystemExit(f"Expected only vime to be installed, got: {sorted(installed)}")
print("installed distributions delta:", sorted(installed))
PY
)

mkdir -p dist
mv "$wheel" dist/

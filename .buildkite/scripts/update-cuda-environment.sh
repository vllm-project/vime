#!/usr/bin/env bash
# Run once in each CUDA test container, from the Buildkite checkout.
set -euo pipefail

image="/root/vime"
megatron="/root/Megatron-LM"

need_image() {
    echo "Cannot reuse CUDA image: $1. Set VIME_CI_IMAGE to a matching candidate." >&2
    exit 1
}

image_inputs() (
    cd "$1"
    # Ignore build outputs left by the int4_qat wheel build.
    git ls-files -- vime/backends/megatron_utils/kernels/int4_qat || exit 1
    find docker/patch -name '*.patch' ! -path "$megatron_patch" | sort
)

docker_arg() {
    awk -F= -v key="ARG $1" '$1 == key {print $2; exit}' docker/Dockerfile
}

runtime_files() {
    local patches=("$2")
    if [[ "$1" == vllm ]]; then
        patches=("$image/$2" "$2")
    fi
    # --numstat only shows the destination of a rename or copy. Accept
    # ordinary Python file additions/deletions, but no other summary entries.
    LC_ALL=C git apply --numstat --summary "${patches[@]}" |
        awk -F '\t' -v pkg="$1" '
            /^ (create|delete) mode 100(644|755) / {next}
            $1 == "-" || $3 !~ ("^" pkg "/.*[.]py$") {exit 1}
            {print $3}
        ' | sort -u || need_image "$2 is not a runtime Python patch"
}

clear_bytecode() {
    local file name
    while IFS= read -r file; do
        [[ -n "$file" ]] || continue
        name=${file##*/}
        rm -f "$1/${file%/*}/__pycache__/${name%.py}."*.pyc
    done <<< "$2"
}

# Compare against the copy baked into the image before installing this checkout.
[[ ! "$image" -ef . ]] || need_image "checkout hides $image"
for path in docker/entrypoint.sh docker/cuda-compat.sh; do
    cmp -s "$image/$path" "$path" || need_image "$path changed"
done

patch_dir="docker/patch/$(docker_arg PATCH_VERSION)"
megatron_patch="$patch_dir/megatron.patch"
[[ "$(git -C "$megatron" rev-parse HEAD)" == "$(docker_arg MEGATRON_COMMIT)" ]] || need_image "Megatron commit differs"
megatron_files=$(runtime_files megatron "$megatron_patch")

# The two stacks must have the same replay order, even if other build steps differ.
patch_order() {
    sed -n 's|^[[:space:]]*git apply -v /tmp/\(vllm-[^ ]*\.patch\).*|\1|p' "$1/docker/Dockerfile"
}

order=$(patch_order .)
image_order=$(patch_order "$image")
[[ "$order" == "$image_order" ]] || need_image "vLLM patch order changed"
vllm_patches=()
while read -r name; do
    [[ -n "$name" ]] && vllm_patches+=("$patch_dir/$name")
done <<< "$order"

inputs=$(image_inputs .)
[[ "$inputs" == "$(image_inputs "$image")" ]] || need_image "patch or kernel files added or removed"
vllm_files=""
while IFS= read -r path; do
    cmp -s "$image/$path" "$path" && continue
    if [[ " ${vllm_patches[*]} " == *" $path "* ]]; then
        vllm_files+="$(runtime_files vllm "$path")"$'\n'
    else
        need_image "$path changed"
    fi
done <<< "$inputs"

if ! cmp -s requirements.txt "/tmp/requirements.txt"; then
    echo "--- Installing CUDA requirements"
    constraints=$(mktemp)
    trap 'rm -f "$constraints"' EXIT
    cp "${PIP_CONSTRAINT:-/opt/vime/constraints.txt}" "$constraints"
    # Protect the patched packages and NCCL installed after the base constraints.
    python - <<'PY' >> "$constraints"
import os
from importlib.metadata import version

cuda_major = os.environ.get("CUDA_VERSION", "13").split(".")[0]
for name in ("megatron-core", "vllm-router", f"nvidia-nccl-cu{cuda_major}"):
    print(f"{name}=={version(name)}")
PY
    PIP_CONSTRAINT="$constraints" python -m pip install -r requirements.txt
else
    echo "CUDA requirements unchanged"
fi

if [[ -n "$vllm_files" ]]; then
    site=$(python - "$(docker_arg VLLM_COMMIT)" <<'PY'
import sys
from importlib.metadata import distribution

vllm = distribution("vllm")
if sys.argv[1][:9] not in vllm.version:
    sys.exit(f"Expected vLLM {sys.argv[1]}, found {vllm.version}. Set VIME_CI_IMAGE to a matching candidate.")
print(vllm.locate_file(""))
PY
    )
    # Several patches touch the same files. Undo the full stack in reverse.
    for ((i=${#vllm_patches[@]}-1; i>=0; i--)); do
        echo "Reverting ${vllm_patches[i]}"
        git -C "$site" apply --whitespace=nowarn --reverse "$image/${vllm_patches[i]}"
    done
    for path in "${vllm_patches[@]}"; do
        echo "Applying $path"
        git -C "$site" apply --whitespace=nowarn "$PWD/$path"
    done
    clear_bytecode "$site" "$vllm_files"
else
    echo "vLLM patches unchanged"
fi

echo "--- Restoring Megatron to HEAD and applying megatron.patch"
# Include files dropped by the new patch when clearing bytecode.
megatron_files+=$'\n'"$(git -C "$megatron" diff --name-only --no-renames HEAD -- 'megatron/*.py')"
git -C "$megatron" restore --source=HEAD --staged --worktree -- megatron/
git -C "$megatron" apply --3way "$PWD/$megatron_patch"
clear_bytecode "$megatron" "$megatron_files"

echo "--- Installing VIME from checkout"
python -m pip install -e . --no-deps --break-system-packages

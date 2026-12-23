"""
Trim the number of decoder layers in a sharded safetensors checkpoint, so
large models can be loaded and trained cheaply on small test clusters.

Kept layers are remapped to contiguous ids 0..N-1 (HF loads layers by name,
so keeping raw high ids would leave early layers randomly initialized).
Three ways to pick layers:

* --num_layers + --keep-strategy head|tail|even:
    head  = first N layers (original behavior, default)
    tail  = last N layers; their output distribution is closest to what the
            lm_head expects, so a short continued-pretraining recovers most
            easily (recommended before trimming for fine-tuning)
    even  = N layers uniformly sampled across the depth
* --keep-layer-type: restrict the candidate pool to one layer type
  (gdn/linear_attention vs qsa/full_attention) before the strategy picks.
* --keep-layers: keep an explicit set of original 0-based layer ids, e.g. to
  retain the single PLE layer that owns the huge n-gram table.

Configs are updated as needed: layer count, `layer_types` re-sliced and
`ple_layer_ids` remapped onto the kept ids (fields absent from the source
config are skipped). Model-level `mtp.*` draft weights are kept verbatim
by default; `--exclude-mtp` drops them (see the flag help for details).

Re-sharding is streaming: peak host RAM is one output shard
(--max_shard_size_gb) plus one tensor, not the whole kept model.

Examples:
# keep the last 12 layers
python examples/small_for_large/trim_safetensor_layers.py \
  --model_dir /path/to/models/Qwen3.8-Flash-Next \
  --out_dir  /path/to/models/Qwen3.8-Flash-Next-12layer-tail \
  --num_layers 12 \
  --keep-strategy tail

# keep 12 explicit layers incl. the PLE layer (and the MTP draft, by default)
python examples/small_for_large/trim_safetensor_layers.py \
  --model_dir /path/to/models/Qwen3.8-Flash-Next \
  --out_dir  /path/to/models/Qwen3.8-Flash-Next-12layer-ple-mtp \
  --keep-layers 0,1,2,3,40-47

# same slice without the MTP draft module
python examples/small_for_large/trim_safetensor_layers.py \
  --model_dir /path/to/models/Qwen3.8-Flash-Next \
  --out_dir  /path/to/models/Qwen3.8-Flash-Next-12layer-ple \
  --keep-layers 0,1,2,3,40-47 \
  --exclude-mtp
"""

import argparse
import glob
import json
import os
import re
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file


# Matches both the flat layout (model.layers.N.*) and the VLM-nested layout
# (model.language_model.layers.N.*). Anchored on "model." so visual towers
# (model.visual.*) and mtp.layers.* stay non-layer keys kept unconditionally.
LAYER_ID_RE = re.compile(r"^model\.(?:language_model\.)?layers\.(\d+)\..+")
LAYER_PREFIX_RE = re.compile(r"^(model\.(?:language_model\.)?layers\.)\d+\.")

# MTP (draft) layer ids inside the model-level mtp.* keys. These are
# DRAFT-LOCAL (mtp.layers.0..mtp_num_hidden_layers-1), independent of the
# decoder-layer remap: both HF and vLLM build the draft layers from
# mtp_num_hidden_layers, so mtp.* keys are kept verbatim and only validated.
MTP_LAYER_ID_RE = re.compile(r"^mtp\.layers\.(\d+)\.")


def _text_config(cfg: dict) -> dict:
    """Return the text config dict, descending into VLM-nested text_config if present."""
    tc = cfg.get("text_config")
    return tc if isinstance(tc, dict) else cfg


LAYER_TYPE_ALIASES = {
    "gdn": "linear_attention",
    "linear": "linear_attention",
    "linear_attention": "linear_attention",
    # QSA layers (with indexer) report 'full_attention' in this model family;
    # other upstream spellings are normalized to the same canonical value:
    "qsa": "full_attention",
    "full": "full_attention",
    "full_attention": "full_attention",
    "indexed": "indexed_attention",
    "indexed_attention": "indexed_attention",
}


def select_layer_ids(candidates: list[int], num_layers: int, strategy: str) -> list[int]:
    """Return the sorted list of original layer indices to keep.

    ``candidates`` is the ordered pool of original layer ids (all layers, or the
    ones matching --keep-layer-type). The strategy picks N of them:

    head  -> first N of the pool (original behavior; layers 0..N-1)
    tail  -> last N of the pool; their output distribution is closest to what
             the lm_head expects, so the residual stream is least mismatched
             and a short continued-pretraining can recover it.
    even  -> N layers uniformly sampled across the pool.
    """
    if num_layers > len(candidates):
        raise ValueError(f"num_layers ({num_layers}) > candidate layers ({len(candidates)})")
    if strategy == "head":
        return list(candidates[:num_layers])
    if strategy == "tail":
        return list(candidates[-num_layers:])
    if strategy == "even":
        if num_layers == 1:
            return [candidates[0]]
        pos = sorted({round(i * (len(candidates) - 1) / (num_layers - 1)) for i in range(num_layers)})
        return [candidates[p] for p in pos]
    raise ValueError(f"Unknown keep-strategy: {strategy!r} (expected head|tail|even)")


def parse_keep_layers(spec: str) -> list[int]:
    """Parse an explicit keep-list of original layer ids: "1,45,46,47" or "1,45-47".

    Returns the sorted, de-duplicated list. Ids are 0-based original layer
    indices, as printed by this tool ("kept original layer ids").
    """
    ids: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            lo, hi = int(a), int(b)
            if hi < lo:
                raise ValueError(f"Bad range {part!r} in --keep-layers (hi < lo)")
            ids.extend(range(lo, hi + 1))
        else:
            ids.append(int(part))
    if not ids:
        raise ValueError(f"--keep-layers {spec!r} parsed to an empty selection")
    return sorted(set(ids))


def remap_layer_key(key: str, new_id: int) -> str:
    """Rewrite the layer index in an HF key, e.g. model.layers.50.* -> model.layers.0.*
    (preserves the language_model nesting for VLM layouts)"""
    return LAYER_PREFIX_RE.sub(lambda m: f"{m.group(1)}{new_id}.", key)


DEFAULT_ASSET_ALLOWLIST = {
    # tokenizer & processors
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "spiece.model",
    "sentencepiece.bpe.model",
    "processing_config.json",
    "preprocessor_config.json",
    # generation & prompt template
    "generation_config.json",
    "chat_template.jinja",
    # misc docs / licenses
    "README",
    "README.md",
    "LICENSE",
    "LICENSE.txt",
    "NOTICE",
}


def list_safetensor_files(model_dir: str) -> list[str]:
    return sorted([f for f in os.listdir(model_dir) if f.endswith(".safetensors")])


def tensor_nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def copy_model_assets(src_dir: str, dst_dir: str, extra_includes: list[str]):
    """
    Copy non-weight assets from src_dir to dst_dir.
    Skips any *.safetensors and model.safetensors.index.json (we regenerate them),
    and also skips config.json here because we will rewrite it after updating num_layers.
    """
    os.makedirs(dst_dir, exist_ok=True)

    # 1) Copy allowlisted fixed filenames if they exist
    copied = []
    for name in DEFAULT_ASSET_ALLOWLIST:
        src = os.path.join(src_dir, name)
        if os.path.exists(src) and os.path.isfile(src):
            shutil.copy2(src, os.path.join(dst_dir, name))
            copied.append(name)

    # 2) Apply extra include globs provided by user (e.g., *.md, *.jinja2)
    for pattern in extra_includes:
        for src in glob.glob(os.path.join(src_dir, pattern)):
            bn = os.path.basename(src)
            # skip known weights / index / config (config handled separately)
            if bn.endswith(".safetensors") or bn == "model.safetensors.index.json" or bn == "config.json":
                continue
            if os.path.isfile(src):
                dst = os.path.join(dst_dir, bn)
                # don’t overwrite existing allowlisted copies needlessly
                if not os.path.exists(dst):
                    shutil.copy2(src, dst)
                    copied.append(bn)

    # 3) Copy tokenizer folder if exists (some repos pack assets under subfolder)
    tok_dir_candidates = ["tokenizer", "assets", "processor"]
    for sub in tok_dir_candidates:
        src_sub = os.path.join(src_dir, sub)
        if os.path.isdir(src_sub):
            dst_sub = os.path.join(dst_dir, sub)
            if not os.path.exists(dst_sub):
                shutil.copytree(src_sub, dst_sub, dirs_exist_ok=True)
                copied.append(f"{sub}/")

    if copied:
        print(
            f"🧩 Copied {len(copied)} asset(s): "
            + ", ".join(sorted(set(copied))[:10])
            + (" ..." if len(set(copied)) > 10 else "")
        )
    else:
        print("🧩 No extra assets found to copy (besides config.json which we will rewrite).")


def trim_and_reshard(
    model_dir: str,
    num_layers: int = None,
    out_dir: str = "",
    max_shard_size_gb: float = 5.0,
    write_skipped: bool = False,
    preview_per_shard: int = 10,
    asset_includes: list[str] = None,
    keep_strategy: str = "head",
    keep_layer_type: str = None,
    keep_layers: list[int] = None,
    exclude_mtp: bool = False,
):
    if asset_includes is None:
        asset_includes = []
    if not out_dir:
        raise ValueError("out_dir is required")
    os.makedirs(out_dir, exist_ok=True)

    # Total layer count from the SOURCE config.json: needed to pick
    # head/tail/even layers and remap kept ones to contiguous 0..N-1 (raw
    # high ids like 50..61 would leave layers 0..11 randomly initialized).
    # VLM configs nest the text model under text_config, so look there first.
    cfg_in = os.path.join(model_dir, "config.json")
    total_layers = None
    if os.path.exists(cfg_in):
        try:
            cfg = json.load(open(cfg_in))
            for scope in (_text_config(cfg), cfg):
                for k in ["num_hidden_layers", "n_layer", "num_layers"]:
                    if isinstance(scope.get(k), int):
                        total_layers = scope[k]
                        break
                if total_layers is not None:
                    break
        except Exception as e:
            print(f"Warning: failed to read config.json for total layer count: {e}")
    if total_layers is None:
        raise RuntimeError(
            "Could not determine total layer count from config.json "
            "(looked for num_hidden_layers/n_layer/num_layers)."
        )

    # Optional --keep-layer-type filter (linear_attention=GDN,
    # full_attention=QSA): restricts the candidate pool before the
    # head/tail/even strategy picks N of them.
    src_layer_types = None
    if os.path.exists(cfg_in):
        try:
            src_layer_types = _text_config(json.load(open(cfg_in))).get("layer_types")
        except Exception as e:
            print(f"Warning: failed to read config.json layer_types: {e}")

    # Declared MTP (draft) layer count from the SOURCE config, used to
    # cross-check the kept mtp.* weights: a config/weights mismatch would
    # leave part of the draft randomly initialized, so we fail loudly.
    mtp_declared = None
    if os.path.exists(cfg_in):
        try:
            mtp_cfg = json.load(open(cfg_in))
            for scope in (_text_config(mtp_cfg), mtp_cfg):
                if isinstance(scope.get("mtp_num_hidden_layers"), int):
                    mtp_declared = scope["mtp_num_hidden_layers"]
                    break
        except Exception as e:
            print(f"Warning: failed to read config.json mtp_num_hidden_layers: {e}")

    candidates = list(range(total_layers))
    if keep_layer_type is not None:
        want = LAYER_TYPE_ALIASES.get(keep_layer_type, keep_layer_type)
        if not isinstance(src_layer_types, list) or len(src_layer_types) != total_layers:
            raise RuntimeError(
                f"--keep-layer-type requires config.json layer_types with "
                f"{total_layers} entries; got "
                f"{src_layer_types if src_layer_types is None else len(src_layer_types)}"
            )
        unknown = sorted(set(src_layer_types) - set(LAYER_TYPE_ALIASES.values()))
        if unknown:
            print(f"Warning: unrecognized layer_types values {unknown} are never kept")
        candidates = [i for i, t in enumerate(src_layer_types) if t == want]
        if not candidates:
            raise RuntimeError(
                f"--keep-layer-type {keep_layer_type!r} (={want!r}) matched 0 of "
                f"{total_layers} layers; available layer_types: "
                f"{sorted(set(src_layer_types))}"
            )
        print(
            f"keep-layer-type {keep_layer_type!r} -> {want!r}: "
            f"{len(candidates)} of {total_layers} candidate layers {candidates}"
        )

    # Explicit --keep-layers takes precedence over the strategy. It bypasses the
    # --keep-layer-type candidate filter (the explicit list is authoritative).
    if keep_layers is not None:
        if keep_layer_type is not None:
            raise ValueError("--keep-layers and --keep-layer-type are mutually exclusive")
        bad = [i for i in keep_layers if not (0 <= i < total_layers)]
        if bad:
            raise ValueError(
                f"--keep-layers ids {bad} are outside 0..{total_layers - 1} "
                f"(ids are 0-based original layer indices)"
            )
        selected = keep_layers
        if num_layers is not None and num_layers != len(selected):
            raise ValueError(
                f"--num_layers ({num_layers}) conflicts with --keep-layers "
                f"({len(selected)} layers: {selected}); drop --num_layers or match it"
            )
    else:
        if num_layers is None:
            raise ValueError("--num_layers is required unless --keep-layers is given")
        selected = select_layer_ids(candidates, num_layers, keep_strategy)
    num_layers = len(selected)

    old_to_new = {old: new for new, old in enumerate(selected)}
    selected_set = set(selected)

    # Copy auxiliary assets first (except config.json and weights/index)
    copy_model_assets(model_dir, out_dir, asset_includes)

    files = list_safetensor_files(model_dir)
    if not files:
        raise FileNotFoundError(f"No .safetensors found in {model_dir}")

    kept_keys_global: list[str] = []
    skipped_keys_global: list[str] = []

    if keep_layers is not None:
        print(f"Trimming {model_dir}: keep-layers={keep_layers}, total_layers={total_layers}")
    else:
        print(
            f"Trimming {model_dir}: keep-strategy={keep_strategy}, "
            f"num_layers={num_layers}, total_layers={total_layers}"
        )
    print(f"  kept original layer ids: {selected}")
    print(f"  remapped to new ids:     0..{num_layers - 1}")
    if exclude_mtp:
        print("  mtp.* weights are excluded (mtp_num_hidden_layers zeroed in config)")
    else:
        print(
            "  mtp.* weights are kept verbatim (draft-local mtp.layers ids, "
            "mtp_num_hidden_layers preserved) — validated after the sweep"
        )

    # ---- Streaming re-shard ----
    # Hold at most one output shard plus one tensor in memory, so slices with
    # huge tensors (e.g. the PLE n-gram table) never need full collection in
    # host RAM. Shards are written under temp sequential names first (the
    # "of-N" total is only known at the end) and renamed to the final
    # model-XXXXX-of-YYYYY names afterwards.
    max_bytes = int(max_shard_size_gb * (1024**3))
    current: list[tuple[str, torch.Tensor]] = []
    current_size = 0
    total_size = 0
    tmp_shard_files: list[str] = []  # temp file names, in order
    tmp_shard_keys: list[list[str]] = []  # final keys per temp shard, in order
    ple_shard_count = 0
    ple_shard_bytes = 0
    mtp_kept_count = 0
    mtp_kept_bytes = 0
    mtp_layer_ids_seen = set()

    def _flush_current_shard():
        nonlocal current, current_size
        if not current:
            return
        tmp_name = f"_tmp_shard_{len(tmp_shard_files) + 1}.safetensors"
        save_file({k: t for k, t in current}, os.path.join(out_dir, tmp_name))
        tmp_shard_files.append(tmp_name)
        tmp_shard_keys.append([k for k, _ in current])
        print(f"📝 wrote output shard {len(tmp_shard_files)} with {len(current)} tensors")
        current, current_size = [], 0  # release the shard's tensors

    def _emit(new_k: str, t: torch.Tensor):
        nonlocal current, current_size, total_size, ple_shard_count, ple_shard_bytes
        nonlocal mtp_kept_count, mtp_kept_bytes
        sz = tensor_nbytes(t)
        if current and current_size + sz > max_bytes:
            _flush_current_shard()
        current.append((new_k, t))
        current_size += sz
        total_size += sz
        if ".ngram_embedding.shard_" in new_k:
            ple_shard_count += 1
            ple_shard_bytes += sz
        if new_k.startswith("mtp."):
            mtp_kept_count += 1
            mtp_kept_bytes += sz
            m = MTP_LAYER_ID_RE.match(new_k)
            if m:
                mtp_layer_ids_seen.add(int(m.group(1)))

    for fn in files:
        in_path = os.path.join(model_dir, fn)
        kept: list[str] = []
        skipped: list[str] = []
        with safe_open(in_path, framework="pt") as f:
            for k in f.keys():
                if exclude_mtp and k.startswith("mtp."):
                    skipped.append(k)
                    continue
                m = LAYER_ID_RE.match(k)
                if m:
                    lid = int(m.group(1))
                    if lid in selected_set:
                        new_id = old_to_new[lid]
                        new_k = remap_layer_key(k, new_id) if new_id != lid else k
                        kept.append(k)  # audit keeps ORIGINAL key
                        _emit(new_k, f.get_tensor(k))  # saved uses REMAPPED key
                    else:
                        skipped.append(k)
                else:
                    kept.append(k)
                    _emit(k, f.get_tensor(k))

        # per-shard console preview
        if kept:
            print(f"\n📦 {fn}: kept {len(kept)}, skipped {len(skipped)}")
            for kk in kept[:preview_per_shard]:
                print(f"  └─ {kk}")
            if len(kept) > preview_per_shard:
                print(f"  ... ({len(kept) - preview_per_shard} more)")
        else:
            print(f"{fn}: ⚠️ no tensors kept")

        kept_keys_global.extend(kept)
        if write_skipped:
            skipped_keys_global.extend(skipped)

    _flush_current_shard()

    if not tmp_shard_files:
        raise RuntimeError("No tensors kept at all — check layer prefix or num_layers.")

    # ---- MTP (draft-module) audit ----
    # mtp.* keys are model-level and draft-local: kept verbatim (never
    # remapped) when MTP is not excluded. Cross-check the kept weights
    # against mtp_num_hidden_layers so a mismatch fails loudly here instead
    # of silently leaving part of the draft randomly initialized at load time.
    if exclude_mtp:
        assert not mtp_kept_count  # defensive; the exclude filter drops mtp.*
    else:
        seen_ids = sorted(mtp_layer_ids_seen)
        if mtp_kept_count:
            print(
                f"🚀 MTP: kept {mtp_kept_count} mtp.* tensors "
                f"(~{mtp_kept_bytes / (1024**3):.2f} GiB), draft layer ids {seen_ids}"
            )
            if seen_ids != list(range(len(seen_ids))):
                raise RuntimeError(
                    f"mtp.layers.* ids are not contiguous from 0: {seen_ids} — "
                    "the HF/vLLM draft builds layers 0..mtp_num_hidden_layers-1."
                )
            if mtp_declared is None:
                print(
                    "Warning: kept mtp.* weights but config.json has no "
                    "mtp_num_hidden_layers — HF will not build the draft module; "
                    "verify the trimmed config manually."
                )
            elif mtp_declared != len(seen_ids):
                raise RuntimeError(
                    f"config declares mtp_num_hidden_layers={mtp_declared} but the "
                    f"checkpoint carries {len(seen_ids)} mtp.layers.* layer(s) — "
                    "keeping both would leave part of the draft randomly initialized."
                )
        elif mtp_declared:
            raise RuntimeError(
                f"config declares mtp_num_hidden_layers={mtp_declared} but no mtp.* "
                "weights were found in the safetensors — the draft module would be "
                "randomly initialized. Pass --exclude-mtp to zero the config field, "
                "or fix the source checkpoint."
            )

    # Write audit files
    kept_path = os.path.join(out_dir, "kept_keys.txt")
    with open(kept_path, "w") as f:
        for k in kept_keys_global:
            f.write(k + "\n")
    print(f"\n🗒️  Wrote kept tensor list: {kept_path} (total {len(kept_keys_global)})")

    if write_skipped:
        skipped_path = os.path.join(out_dir, "skipped_keys.txt")
        with open(skipped_path, "w") as f:
            for k in skipped_keys_global:
                f.write(k + "\n")
        print(f"🗒️  Wrote skipped tensor list: {skipped_path} (total {len(skipped_keys_global)})")

    # Rename temp shards to the final model-XXXXX-of-YYYYY names and build the
    # index weight_map from the recorded key order.
    weight_map: dict[str, str] = {}
    pad = max(5, len(str(len(tmp_shard_files))))
    for i, (tmp_name, keys) in enumerate(zip(tmp_shard_files, tmp_shard_keys, strict=True), 1):
        fname = f"model-{i:0{pad}d}-of-{len(tmp_shard_files):0{pad}d}.safetensors"
        os.rename(os.path.join(out_dir, tmp_name), os.path.join(out_dir, fname))
        for k in keys:
            weight_map[k] = fname

    index_obj = {"weight_map": weight_map, "metadata": {"total_size": total_size, "format": "safetensors"}}

    with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
        json.dump(index_obj, f, indent=2)

    if ple_shard_count:
        print(
            f"📋 PLE n-gram table: kept {ple_shard_count} shard tensors "
            f"(~{ple_shard_bytes / (1024**3):.1f} GiB) — host-RAM/HBM budget accordingly"
        )

    # Update and write config.json last (overrides any copied one)
    if os.path.exists(cfg_in):
        cfg = json.load(open(cfg_in))
        tc = _text_config(cfg)
        for scope_name, scope in (("text_config", tc), ("top-level", cfg)):
            for k in ["num_hidden_layers", "n_layer", "num_layers"]:
                if isinstance(scope.get(k), int):
                    print(f"Updating {scope_name}.{k}: {scope[k]} → {num_layers}")
                    scope[k] = num_layers

        # layer_types (GDN/QSA alternation) must be re-sliced onto the
        # remapped contiguous ids, or the trimmed model would mislabel layers
        # and fail weight loading.
        old_types = tc.get("layer_types")
        if isinstance(old_types, list) and len(old_types) == total_layers:
            new_types = [old_types[i] for i in selected]
            print(f"Updating text_config.layer_types: remapped for kept layers {selected}")
            print(f"  new layer_types: {new_types}")
            tc["layer_types"] = new_types
        elif isinstance(old_types, list):
            print(
                f"Warning: layer_types has {len(old_types)} entries, expected {total_layers}; "
                "left unchanged — verify the trimmed config manually."
            )

        # 1-based ple_layer_ids are remapped to the new ids; a dropped PLE
        # layer also drops its n-gram table (the table weights live under
        # the layer, so they are excluded automatically).
        ple_ids = tc.get("ple_layer_ids")
        if isinstance(ple_ids, list):
            kept_ple, dropped_ple = [], []
            for pid in ple_ids:
                old_id = pid - 1
                if old_id in old_to_new:
                    kept_ple.append(old_to_new[old_id] + 1)
                else:
                    dropped_ple.append(pid)
            if dropped_ple:
                print(
                    f"Warning: PLE layer(s) {dropped_ple} dropped — their n-gram tables "
                    "(the bulk of the checkpoint) are excluded automatically; "
                    "ple_layer_ids is set to the kept ones only."
                )
            if kept_ple != ple_ids or dropped_ple:
                print(f"Updating text_config.ple_layer_ids: {ple_ids} → {kept_ple}")
                tc["ple_layer_ids"] = kept_ple
            if not kept_ple:
                print("   (no PLE layers kept — the trimmed model runs PLE-free)")

        # --exclude-mtp: zero the MTP gate so neither HF nor vLLM builds the
        # draft module whose mtp.* weights were dropped above. Keeping MTP
        # (default) preserves the field as-is (validated above).
        if exclude_mtp:
            for scope_name, scope in (("text_config", tc), ("top-level", cfg)):
                if isinstance(scope.get("mtp_num_hidden_layers"), int) and scope["mtp_num_hidden_layers"]:
                    print(f"Updating {scope_name}.mtp_num_hidden_layers: {scope['mtp_num_hidden_layers']} → 0")
                    scope["mtp_num_hidden_layers"] = 0

        json.dump(cfg, open(os.path.join(out_dir, "config.json"), "w"), indent=2)
    else:
        print("Warning: no config.json found to update.")

    print(f"\n✅ Done. Trimmed model with {num_layers} layers saved to {out_dir}")
    print("   Load with from_pretrained(out_dir) — HF will use model.safetensors.index.json.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument(
        "--num_layers",
        type=int,
        default=None,
        help="How many layers to keep (head/tail/even strategies). Required unless " "--keep-layers is given.",
    )
    ap.add_argument("--max_shard_size_gb", type=float, default=5.0)
    ap.add_argument("--write_skipped", action="store_true", help="Also write skipped_keys.txt for auditing.")
    ap.add_argument("--preview_per_shard", type=int, default=10, help="How many kept keys to print per shard.")
    ap.add_argument(
        "--asset-include",
        action="append",
        default=[],
        help="Extra glob(s) of assets to copy (e.g., '*.md'). Can be used multiple times.",
    )
    ap.add_argument(
        "--keep-strategy",
        choices=["head", "tail", "even"],
        default="head",
        help="Which layers to keep: head=first N (original behavior, default), "
        "tail=last N, even=uniformly sampled N. tail is recommended before a short "
        "continued-pretraining because the kept layers' output distribution is closest "
        "to the lm_head input (least residual-stream mismatch).",
    )
    ap.add_argument(
        "--keep-layer-type",
        default=None,
        help="Restrict the candidate pool to one layer type before applying the "
        "strategy (gdn|linear_attention or qsa|full_attention). Requires "
        "config.json layer_types.",
    )
    ap.add_argument(
        "--keep-layers",
        default=None,
        help="Explicit 0-based original layer ids to keep, e.g. '1,45,46,47' or "
        "'1,45-47'. Takes precedence over --keep-strategy/--keep-layer-type. Use this "
        "to include specific layers such as the PLE layer (the one owning the huge "
        "n-gram table).",
    )
    ap.add_argument(
        "--exclude-mtp",
        action="store_true",
        default=False,
        help="Drop the model-level mtp.* weights (draft layer) and zero "
        "mtp_num_hidden_layers in the config so nothing builds the draft module. "
        "By default (without this flag) the mtp.* draft weights are KEPT verbatim: "
        "their mtp.layers.* ids are draft-local and independent of the decoder-"
        "layer remap, and are validated against mtp_num_hidden_layers so a "
        "config/weights mismatch (partially random draft) fails loudly.",
    )
    args = ap.parse_args()

    trim_and_reshard(
        args.model_dir,
        args.num_layers,
        args.out_dir,
        max_shard_size_gb=args.max_shard_size_gb,
        write_skipped=args.write_skipped,
        preview_per_shard=args.preview_per_shard,
        asset_includes=args.asset_include,
        keep_strategy=args.keep_strategy,
        keep_layer_type=args.keep_layer_type,
        keep_layers=parse_keep_layers(args.keep_layers) if args.keep_layers else None,
        exclude_mtp=args.exclude_mtp,
    )

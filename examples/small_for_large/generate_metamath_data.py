#!/usr/bin/env python
"""
Batch-infer MetaMathQA with Qwen3.8-Flash-Next, keeping only samples the model answers correctly,
and write a parquet dataset directly usable for SFT. Each sample has only the messages column,
holding one question/answer pair (single turn); the example below is from real output:

  user message = build_prompt template + problem statement:

      Solve the following math problem step by step. ...
      Gracie and Joe are choosing numbers on the complex plane. ...
      Remember to put your answer on its own line after "Answer:".

  assistant message = raw model output (a leading think tag is added if missing):

      <think>We need answer simple math. ...
      </think>

      The distance between two points on the complex plane is ...
      Answer: \\boxed{\\sqrt{5}}

NPU/vLLM runtime env vars are preset (HCCL timeout/buffers, memory allocation
policy, etc.; same-named vars exported on the command line take precedence), proxy vars are removed. Usage is just picking devices + three paths:

    ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python generate_metamath_data.py \\
        --model /path/to/models/Qwen3.8-Flash-Next \\
        --dataset /path/to/datasets/MetaMathQA \\
        --output-dir /path/to/datasets/metamath_qwen38
"""

import argparse
import itertools
import json
import os
import re
import time

# Offline by default; override with HF_HUB_OFFLINE=0 python ... to pull data from the Hub
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# ---------- NPU / vLLM runtime env ----------
# setdefault: same-named vars already exported win; proxy vars are removed.
for _k, _v in {
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "HCCL_CONNECT_TIMEOUT": "7200",
    "HCCL_BUFFSIZE": "1024",
    "HCCL_BUFFSIZE_EP": "2048",
    "VLLM_USE_AOT_COMPILE": "0",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "VLLM_ENGINE_READY_TIMEOUT_S": "1800",
}.items():
    os.environ.setdefault(_k, _v)
for _k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
    os.environ.pop(_k, None)


# ---------- Prompt template ----------
_PROMPT_PREFIX = (
    "Solve the following math problem step by step. "
    "The last line of your response should be of the form "
    r"Answer: \boxed{$Answer} where $Answer is the answer to the problem."
    "\n\n"
)
_PROMPT_SUFFIX = '\n\nRemember to put your answer on its own line after "Answer:".'

_THINK_OPEN = "<" + "think" + ">"
_THINK_CLOSE = "</" + "think" + ">"


def build_prompt(problem: str) -> str:
    return _PROMPT_PREFIX + problem + _PROMPT_SUFFIX


# ---------- thinking output handling ----------
def split_final_response(text: str) -> str:
    if _THINK_CLOSE in text:
        return text.split(_THINK_CLOSE)[-1]
    return text


def normalize_assistant(text: str) -> str:
    if not text:
        return text
    if text.startswith(_THINK_OPEN):
        return text
    return _THINK_OPEN + text


# ---------- Answer extraction ----------
def extract_boxed(text: str, from_idx: int = 0) -> str | None:
    start = text.find(r"\boxed{", from_idx)
    if start == -1:
        return None
    i = start + len(r"\boxed{")
    depth = 1
    while i < len(text):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start + len(r"\boxed{") : i]
        i += 1
    return None


def extract_answer(text: str) -> str | None:
    if not text:
        return None
    # 1) \boxed{...} after "Answer:"
    m = re.search(r"Answer\s*:\s*", text)
    if m:
        after = text[m.end() :]
        boxed = extract_boxed(after)
        if boxed is not None:
            return boxed.strip()
        line = after.strip().split("\n", 1)[0].strip()
        if line:
            return line.rstrip(".").strip()
    # 2) any \boxed{...}, take the last one
    last = text.rfind(r"\boxed{")
    if last != -1:
        boxed = extract_boxed(text, last)
        if boxed is not None:
            return boxed.strip()
    # 3) "The answer is : X"
    m = re.search(r"[Tt]he answer is\s*:?\s*(.+)", text)
    if m:
        return m.group(1).strip().rstrip(".").split("\n")[0].strip()
    # 4) last number / fraction
    nums = re.findall(r"-?\d+(?:\.\d+)?(?:\s*/\s*\d+)?", text)
    if nums:
        return nums[-1].replace(" ", "")
    return None


def extract_pred_answer(full_output: str) -> str | None:
    if not full_output:
        return None
    return extract_answer(split_final_response(full_output))


# ---------- Answer verification ----------
try:
    from math_verify import parse as _mv_parse
    from math_verify import verify as _mv_verify

    _HAS_MV = True
except Exception:
    _HAS_MV = False


def _normalize(s: str) -> str:
    s = str(s).strip().lower()
    for ch in (" ", "$", r"\!", r"\,", r"\;", r"\:"):
        s = s.replace(ch, "")
    s = s.replace(r"\dfrac", r"\frac")
    return s


def is_correct(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    pred = str(pred).strip()
    gold = str(gold).strip()
    if not pred or not gold:
        return False
    if _normalize(pred) == _normalize(gold):
        return True
    if _HAS_MV:
        try:
            return bool(_mv_verify(_mv_parse(f"\\boxed{{{gold}}}"), _mv_parse(f"\\boxed{{{pred}}}")))
        except Exception:
            pass
    return _normalize(pred) == _normalize(gold)


# ---------- Gold answer extraction ----------
def extract_gold(ex: dict, answer_field: str, response_field: str) -> str:
    ans = ex.get(answer_field)
    if ans is not None and str(ans).strip():
        return str(ans).strip()
    resp = ex.get(response_field)
    if resp is not None:
        g = extract_answer(str(resp))
        if g:
            return g.strip()
    return ""


# ---------- Progress (resume) ----------
def load_progress(path: str) -> dict:
    if path and os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_progress(path: str, next_start: int, kept: int, skipped: int) -> None:
    if not path:
        return
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"next_start": next_start, "kept": kept, "skipped": skipped}, f)


# ---------- jsonl -> parquet ----------
def convert_jsonl_to_parquet(jsonl_path: str, parquet_path: str, batch_rows: int = 16384) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets import Dataset

    sample = Dataset.from_dict({"messages": [[{"content": "", "role": "user"}, {"content": "", "role": "assistant"}]]})
    schema = sample.data.schema

    n = 0
    rows = []
    with pq.ParquetWriter(parquet_path, schema) as writer:
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                rows.append([{"content": m["content"], "role": m["role"]} for m in rec["messages"]])
                n += 1
                if len(rows) >= batch_rows:
                    writer.write_table(pa.Table.from_pydict({"messages": rows}, schema=schema))
                    rows = []
        if rows:
            writer.write_table(pa.Table.from_pydict({"messages": rows}, schema=schema))
    return n


# ---------- Streaming dataset loading ----------
_READ_CHUNK = 1 << 22  # 4MB


def _iter_jsonl(fp: str):
    with open(fp, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _iter_json_array(fp: str):
    """Stream-parse a top-level JSON array (e.g. MetaMathQA-395K.json), yielding objects one by one.

    Incremental parsing via json.JSONDecoder.raw_decode: a truncated tail object keeps
    reading from the file to complete; only text near the current unfinished object is kept in memory.
    """
    dec = json.JSONDecoder()
    with open(fp, encoding="utf-8") as f:
        buf = ""
        pos = 0
        seen_open = False
        while True:
            # skip separators, make sure the buffer has data
            while True:
                if pos >= len(buf):
                    chunk = f.read(_READ_CHUNK)
                    if not chunk:
                        return
                    buf = buf[pos:] + chunk
                    pos = 0
                    continue
                c = buf[pos]
                if c in " \t\r\n,":
                    pos += 1
                elif c == "[" and not seen_open:
                    seen_open = True
                    pos += 1
                elif c == "]" and seen_open:
                    return  # end of array
                else:
                    break  # object start
            # parse one complete object, keep reading the file if truncated
            while True:
                try:
                    obj, end = dec.raw_decode(buf, pos)
                    break
                except json.JSONDecodeError:
                    chunk = f.read(_READ_CHUNK)
                    if not chunk:
                        raise  # not truncated, genuinely bad data
                    buf = buf[pos:] + chunk
                    pos = 0
            yield obj
            pos = end
            # release the consumed prefix
            if pos > _READ_CHUNK:
                buf = buf[pos:]
                pos = 0


def _iter_parquet(fp: str):
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(fp)
    md = pf.metadata
    print(f"[info] {os.path.basename(fp)}: {md.num_rows} rows, " f"{md.num_row_groups} row groups", flush=True)
    for batch in pf.iter_batches(batch_size=1024):
        yield from batch.to_pylist()


def _iter_arrow_disk(path: str, split: str):
    """save_to_disk layout (dataset_dict.json); arrow is memory-mapped, iteration itself is lazy."""
    from datasets import load_from_disk

    d = load_from_disk(path)
    if hasattr(d, "keys"):  # DatasetDict
        if split not in d:
            raise SystemExit(f"[error] {path} has no split {split!r}, available: {list(d.keys())}")
        d = d[split]
    yield from d


def iter_local_rows(path: str, split: str = "train"):
    """Stream-iterate a local dataset: yield dicts row by row with constant memory.

    path may be a file (jsonl/json/parquet) or a directory:
      - save_to_disk layout (dataset_dict.json) takes precedence;
      - otherwise data files are found recursively (jsonl > json > parquet, sorted by name within each type).
    """
    if os.path.isfile(path):
        files = [path]
    else:
        dd = os.path.join(path, "dataset_dict.json")
        if os.path.exists(dd):
            print(f"[info] save_to_disk layout, loading {path} [{split}]", flush=True)
            yield from _iter_arrow_disk(path, split)
            return
        import glob as _glob

        for ext in (".jsonl", ".json", ".parquet"):
            files = sorted(
                p
                for p in _glob.glob(os.path.join(path, "**", "*" + ext), recursive=True)
                if not os.path.basename(p).startswith(".")
            )
            if files:
                break
        else:
            files = []
    if not files:
        raise SystemExit(
            f"[error] no data files (.json/.jsonl/.parquet) under {path}; "
            f"for the save_to_disk layout make sure dataset_dict.json exists"
        )
    loaders = {".jsonl": _iter_jsonl, ".json": _iter_json_array, ".parquet": _iter_parquet}
    names = ", ".join(os.path.basename(p) for p in files[:5]) + ("..." if len(files) > 5 else "")
    in_mb = sum(os.path.getsize(p) for p in files) / 1e6
    print(f"[info] data files ({len(files)}, {in_mb:.1f} MB total): {names}", flush=True)
    for fp in files:
        ext = os.path.splitext(fp)[1].lower()
        if ext not in loaders:
            raise SystemExit(f"[error] unsupported data file type {fp}")
        print(f"[info] start streaming {os.path.basename(fp)}", flush=True)
        yield from loaders[ext](fp)


def _count_rows(it, every: int = 100000):
    """Wrap a stream with row counting; print read progress (and rate) every `every` rows."""
    n = 0
    t = time.time()
    for row in it:
        n += 1
        if n % every == 0:
            print(f"[info] reading: {n} rows streamed " f"({n / max(time.time() - t, 1e-9):,.0f} rows/s)", flush=True)
        yield row


# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser(
        description="Infer MetaMathQA with Qwen3.8-Flash-Next, keep correctly answered samples, "
        "and write a parquet directly usable for SFT (single messages column with think block)"
    )
    ap.add_argument("--model", default=None, help="Model path (HF format)")
    ap.add_argument(
        "--dataset",
        default=None,
        help="Local dataset path: a file (jsonl/json/parquet) or a directory "
        "(data files found recursively; save_to_disk layout also works), loaded row by row",
    )
    ap.add_argument("--split", default="train")
    ap.add_argument("--query-field", default="query", help="Problem field name")
    ap.add_argument(
        "--answer-field", default="answer", help="Gold answer field name; falls back to --response-field when missing"
    )
    ap.add_argument(
        "--response-field", default="response", help="CoT field to extract gold from when the answer field is missing"
    )
    ap.add_argument(
        "--output-dir",
        default=".",
        help="Output directory; jsonl/parquet/progress default to this directory when not given",
    )
    ap.add_argument(
        "--output",
        default=None,
        help="Intermediate jsonl output path; defaults to <output-dir>/train_sft_<model name>.jsonl",
    )
    ap.add_argument(
        "--parquet-output", default=None, help="Final parquet path; defaults to --output with a .parquet extension"
    )
    ap.add_argument(
        "--convert-only", action="store_true", help="Do not load the model; only convert an existing jsonl to parquet"
    )
    ap.add_argument("--skip-convert", action="store_true", help="Do not convert to parquet after inference")
    ap.add_argument(
        "--progress", default=None, help="Resume progress file; defaults to <output-dir>/train_progress.json"
    )

    ap.add_argument(
        "--tensor-parallel-size", type=int, default=8, help="Tensor parallelism (total devices = TP * PP * DP)"
    )
    ap.add_argument(
        "--pipeline-parallel-size", type=int, default=1, help="Pipeline parallelism (total devices = TP * PP * DP)"
    )
    ap.add_argument(
        "--data-parallel-size", type=int, default=1, help="Data parallelism (total devices = TP * PP * DP)"
    )
    ap.add_argument(
        "--enable-expert-parallel",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Expert Parallelism (enabled by default)",
    )
    ap.add_argument(
        "--distributed-executor-backend",
        default=None,
        choices=[None, "mp", "ray"],
        help="Distributed backend: mp or the default for single-node multi-GPU, ray recommended for multi-node",
    )
    ap.add_argument(
        "--speculative-config",
        default=None,
        help='Speculative decoding config (JSON), e.g. \'{"method": "mtp", "num_speculative_tokens": 3}\'; '
        "disabled when omitted (the model ships mtp draft weights; enabling speeds up decode)",
    )

    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--max-num-seqs", type=int, default=None, help="Max concurrent sequences (vLLM max_num_seqs)")
    ap.add_argument(
        "--cudagraph-capture-sizes",
        default=None,
        help='ACL graph capture sizes, comma separated, e.g. "1,2,4,8,16,32,64,128,256". '
        "One graph per size; with MTP the graph count = target bucket graphs + speculator graphs, "
        "which easily triggers EE1023 (notify resources exhausted) on the full model — set this explicitly",
    )
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--max-new-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--chunk", type=int, default=1024, help="Samples per inference step (resume granularity)")
    ap.add_argument("--start", type=int, default=0, help="Start index")
    ap.add_argument("--end", type=int, default=None, help="End index (exclusive)")
    ap.add_argument("--limit", type=int, default=None, help="Debug: process at most N samples")
    ap.add_argument("--dtype", default="bfloat16", choices=["auto", "bfloat16", "float16"])
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    if args.output is None:
        model_tag = os.path.basename(os.path.normpath(args.model)) if args.model else "model"
        args.output = os.path.join(args.output_dir, f"train_sft_{model_tag}.jsonl")
    if args.progress is None:
        args.progress = os.path.join(args.output_dir, "train_progress.json")
    parquet_path = args.parquet_output
    if parquet_path is None:
        root, _ = os.path.splitext(args.output)
        parquet_path = root + ".parquet"

    if args.convert_only:
        if not os.path.exists(args.output):
            raise SystemExit(f"[error] --convert-only but the intermediate file does not exist: {args.output}")
        n = convert_jsonl_to_parquet(args.output, parquet_path)
        print(f"[done] {args.output} -> {parquet_path} ({n} samples)", flush=True)
        return

    if not args.model:
        raise SystemExit("[error] missing --model (model path)")
    if not args.dataset:
        raise SystemExit("[error] missing --dataset (local dataset path)")

    if not _HAS_MV:
        print(
            "[warn] math_verify is not installed; answer equivalence falls back to string normalization. Strongly recommended: pip install math-verify",
            flush=True,
        )

    from vllm import LLM, SamplingParams

    try:
        from tqdm import tqdm
    except Exception:
        tqdm = lambda x, **kw: x  # noqa: E731

    print(f"[info] streaming dataset {args.dataset}", flush=True)
    rows_iter = _count_rows(iter_local_rows(args.dataset, split=args.split))

    # Probe fields with the first sample
    first_ex = next(rows_iter, None)
    if first_ex is None:
        raise SystemExit(f"[error] {args.dataset} has no samples")
    rows_iter = itertools.chain([first_ex], rows_iter)
    cols = list(first_ex.keys())
    print(f"[info] fields: {cols}", flush=True)
    if args.query_field not in cols:
        raise SystemExit(f"[error] dataset has no problem field {args.query_field!r}, available: {cols}")
    if args.answer_field not in cols and args.response_field not in cols:
        raise SystemExit(
            f"[error] dataset has neither {args.answer_field!r} nor {args.response_field!r}, "
            f"cannot get gold. Available fields: {cols}"
        )

    # Resume start point + cumulative stats
    prev = load_progress(args.progress)
    start = max(int(prev.get("next_start", 0)), args.start)
    end = args.end
    if args.limit is not None:
        end = (start + args.limit) if end is None else min(end, start + args.limit)
    print(
        f"[info] processing from row {start}"
        + (f" to {end} (exclusive)" if end is not None else " to the end of the dataset"),
        flush=True,
    )

    if end is not None and start >= end:
        print("[info] nothing to process (already finished).")
        if not args.skip_convert:
            n = convert_jsonl_to_parquet(args.output, parquet_path)
            print(f"[done] regenerated {parquet_path} ({n} samples)", flush=True)
        return

    # Resume: skip already processed rows
    if start > 0:
        print(f"[info] resume: skipping first {start} rows...", flush=True)
        _t_skip = time.time()
        _skipped = 0
        for _ in rows_iter:
            _skipped += 1
            if _skipped >= start:
                break
            if _skipped % 100000 == 0:
                print(
                    f"[info]   skipped {_skipped}/{start} "
                    f"({_skipped / max(time.time() - _t_skip, 1e-9):,.0f} rows/s)",
                    flush=True,
                )
        print(f"[info] skip done in {time.time() - _t_skip:.1f}s", flush=True)
        if _skipped < start:
            print(
                f"[warn] dataset has only {_skipped} rows, less than the resume start {start}; nothing to process",
                flush=True,
            )
            if not args.skip_convert:
                n = convert_jsonl_to_parquet(args.output, parquet_path)
                print(f"[done] regenerated {parquet_path} ({n} samples)", flush=True)
            return

    total_gpus = args.tensor_parallel_size * args.pipeline_parallel_size * args.data_parallel_size
    print(
        f"[info] loading model {args.model} | total devices={total_gpus} "
        f"(tp={args.tensor_parallel_size}, pp={args.pipeline_parallel_size}, "
        f"dp={args.data_parallel_size}, ep={args.enable_expert_parallel}, "
        f"dtype={args.dtype}, thinking={not args.disable_thinking})",
        flush=True,
    )

    llm_kwargs = dict(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        pipeline_parallel_size=args.pipeline_parallel_size,
        data_parallel_size=args.data_parallel_size,
        enable_expert_parallel=args.enable_expert_parallel,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        trust_remote_code=True,
        dtype=args.dtype,
    )
    if args.distributed_executor_backend:
        llm_kwargs["distributed_executor_backend"] = args.distributed_executor_backend
    if args.speculative_config:
        llm_kwargs["speculative_config"] = json.loads(args.speculative_config)
    if args.max_num_seqs:
        llm_kwargs["max_num_seqs"] = args.max_num_seqs
    if args.cudagraph_capture_sizes:
        llm_kwargs["compilation_config"] = {
            "cudagraph_capture_sizes": [int(x) for x in args.cudagraph_capture_sizes.split(",") if x.strip()]
        }

    llm = LLM(**llm_kwargs)

    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_new_tokens,
        repetition_penalty=args.repetition_penalty,
    )
    chat_template_kwargs = {"enable_thinking": not args.disable_thinking}

    def call_chat(messages_list):
        try:
            return llm.chat(messages_list, sampling_params, use_tqdm=False, chat_template_kwargs=chat_template_kwargs)
        except TypeError as e:
            print(
                f"[warn] llm.chat does not support chat_template_kwargs ({e}), falling back to the template default thinking setting",
                flush=True,
            )
            return llm.chat(messages_list, sampling_params, use_tqdm=False)

    out_mode = "a" if start > 0 else "w"
    if out_mode == "w" and os.path.exists(args.output):
        print(f"[warn] starting from scratch, overwriting existing output file {args.output}", flush=True)
    out_f = open(args.output, out_mode, encoding="utf-8")
    kept = int(prev.get("kept", 0))
    skipped = int(prev.get("skipped", 0))

    cur = start
    pbar = tqdm(total=(end - start) if end is not None else None, desc="inference")
    while end is None or cur < end:
        take = args.chunk if end is None else min(args.chunk, end - cur)
        batch = list(itertools.islice(rows_iter, take))
        if not batch:
            print("[info] dataset exhausted.", flush=True)
            break
        n = len(batch)
        problems = [ex[args.query_field] for ex in batch]
        golds = [extract_gold(ex, args.answer_field, args.response_field) for ex in batch]
        prompts = [build_prompt(p) for p in problems]

        try:
            outputs = call_chat([[{"role": "user", "content": p}] for p in prompts])
        except Exception as e:
            print(f"[warn] inference failed for chunk [{cur},{cur + n}): {e}, skipping this chunk", flush=True)
            skipped += n
            cur += n
            save_progress(args.progress, cur, kept, skipped)
            pbar.update(n)
            continue

        for out, gold, prompt in zip(outputs, golds, prompts, strict=True):
            try:
                text = out.outputs[0].text if out.outputs else ""
                pred = extract_pred_answer(text)
                if is_correct(pred, gold):
                    messages = [
                        {"content": prompt, "role": "user"},
                        {"content": normalize_assistant(text), "role": "assistant"},
                    ]
                    rec = {"messages": messages, "label": gold}
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    kept += 1
                else:
                    skipped += 1
            except Exception:
                skipped += 1

        out_f.flush()
        cur += n
        save_progress(args.progress, cur, kept, skipped)
        pbar.update(n)
        print(
            f"[info] progress {cur}"
            + (f"/{end}" if end is not None else "")
            + f" | total kept={kept} skipped={skipped}",
            flush=True,
        )

    pbar.close()
    out_f.close()
    print(
        f"[done] processed {cur - start} samples, kept {kept} total, dropped {skipped} " f"-> {args.output}",
        flush=True,
    )

    if not args.skip_convert:
        n = convert_jsonl_to_parquet(args.output, parquet_path)
        print(f"[done] wrote SFT parquet: {parquet_path} ({n} samples)", flush=True)


if __name__ == "__main__":
    main()

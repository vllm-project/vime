"""Six-NPU training, sparse weight update and checkpoint inference comparison.

MODEL_PATH and PROMPT_DATA_PATH reuse local inputs. SPARSE_HCCL_RESULT_DIR
stores an independent full checkpoint, sync metrics and both inference results.
SPARSE_HCCL_BASELINE_PROMPT selects the prompt (default: a short arithmetic task).
Token IDs and every generated-token logprob must match exactly; no tolerance.
Run two resident GRPO rounds, or one actor-only offload round with --offload-train.
"""

import copy
import json
import math
import os
import shlex
import socket
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

TEST_ROOT = os.environ.get("HF_HOME") or "/root"
MODEL_DIR = os.environ.get("MODEL_PATH", f"{TEST_ROOT}/models/Qwen3-30B-A3B")
MODEL_REPO = "Qwen/Qwen3-30B-A3B"
TOKENIZER_FILES = ("tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt")
DATASET_DIR = f"{TEST_ROOT}/datasets/dapo-math-17k"
PROMPT_DATA = os.environ.get("PROMPT_DATA_PATH", f"{DATASET_DIR}/dapo-math-17k.jsonl")
RESULT_DIR = os.environ.get("SPARSE_HCCL_RESULT_DIR", f"{TEST_ROOT}/sparse-hccl-e2e-{time.time_ns()}")
BASELINE_PROMPT = os.environ.get("SPARSE_HCCL_BASELINE_PROMPT", "What is 17 + 25? Give the answer in one sentence.")


def _baseline_prompt_ids(model_dir):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": BASELINE_PROMPT}],
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def _check_checkpoint_files(checkpoint: Path, *, managed_model: bool):
    if not (checkpoint / "config.json").is_file():
        raise FileNotFoundError(f"Missing config.json in {checkpoint}")
    index = checkpoint / "model.safetensors.index.json"
    if (
        not managed_model
        and not index.exists()
        and list(checkpoint.glob("*.safetensors")) == [checkpoint / "model.safetensors"]
    ):
        shards = {"model.safetensors"}
    else:
        weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Missing or empty weight_map in {index}")
        shards = set(weight_map.values())

    missing = []
    for name in sorted(shards):
        path = checkpoint / name
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(name)
    if missing:
        raise FileNotFoundError(f"Missing or empty checkpoint files in {checkpoint}: {', '.join(missing)}")


def prepare():
    import vime.utils.external_utils.command_utils as U

    U.exec_command(f"mkdir -p {shlex.quote(f'{TEST_ROOT}/models')} {shlex.quote(f'{TEST_ROOT}/datasets')}")
    managed_model = not os.environ.get("MODEL_PATH")
    model_dir = shlex.quote(MODEL_DIR)
    if managed_model:
        U.exec_command(f"hf download {MODEL_REPO} --local-dir {model_dir}")
    _check_checkpoint_files(Path(MODEL_DIR), managed_model=managed_model)
    try:
        _baseline_prompt_ids(MODEL_DIR)
    except (OSError, ValueError) as exc:
        if not managed_model:
            exc.add_note(f"Check the tokenizer files in MODEL_PATH: {MODEL_DIR}")
            raise
        print(f"Refreshing the Qwen3 tokenizer in {MODEL_DIR} after local loading failed: {exc}", flush=True)
        files = " ".join(TOKENIZER_FILES)
        U.exec_command(f"hf download {MODEL_REPO} {files} --local-dir {model_dir} --force-download")
        _baseline_prompt_ids(MODEL_DIR)
    if not Path(PROMPT_DATA).is_file():
        U.exec_command(
            f"hf download --repo-type dataset zhuzilin/dapo-math-17k --local-dir {shlex.quote(DATASET_DIR)}"
        )


def execute(*, offload_train=False):
    import vime.utils.external_utils.command_utils as U

    model_dir = shlex.quote(MODEL_DIR)
    prompt_data = shlex.quote(PROMPT_DATA)
    checkpoint_args = f"--hf-checkpoint {model_dir} --load {model_dir} --ref-load {model_dir} --no-load-optim "

    rollout_args = (
        f"--prompt-data {prompt_data} "
        "--input-key prompt "
        "--label-key label "
        "--apply-chat-template "
        "--rollout-shuffle "
        "--rm-type deepscaler "
        f"--num-rollout {1 if offload_train else 2} "
        "--rollout-batch-size 2 "
        "--n-samples-per-prompt 4 "
        "--rollout-max-response-len 64 "
        "--rollout-temperature 1 "
        "--global-batch-size 8 "
        "--balance-data "
    )

    parallel_args = (
        "--tensor-model-parallel-size 2 "
        "--sequence-parallel "
        "--pipeline-model-parallel-size 2 "
        "--context-parallel-size 1 "
        "--expert-model-parallel-size 2 "
        "--expert-tensor-parallel-size 1 "
        "--moe-token-dispatcher-type alltoall "
        "--recompute-granularity full "
        "--recompute-method uniform "
        "--recompute-num-layers 1 "
        "--use-dynamic-batch-size "
        "--max-tokens-per-gpu 8192 "
        "--micro-batch-size 1 "
    )

    grpo_args = "--advantage-estimator grpo --use-kl-loss --kl-loss-coef 0.00 --kl-loss-type low_var_kl --entropy-coef 0.001 --eps-clip 0.2 --eps-clip-high 0.28 "

    optimizer_args = "--optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 --optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer "

    vllm_args = (
        "--rollout-num-gpus-per-engine 2 "
        "--vllm-pipeline-parallel-size 1 "
        "--vllm-enable-expert-parallel "
        "--vllm-expert-placement-strategy linear "
        "--vllm-gpu-memory-utilization 0.6 "
        "--vllm-max-model-len 8192 --vllm-max-num-seqs 16 --vllm-max-num-batched-tokens 8192 "
        "--vllm-enforce-eager "
        "--vllm-enable-scale-out "
        """--vllm-additional-config '{"weight_nz_mode":0}' """
    )

    update_weight_args = "--update-weight-mode delta --update-weight-transport sparse_hccl --update-weight-delta-batch-diff 32 --update-weight-delta-batch-gather 32 "

    model_args = "--attention-dropout 0.0 --hidden-dropout 0.0 --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 --attention-backend flash --use-flash-attn --no-gradient-accumulation-fusion "

    runtime_args = (
        "--train-backend megatron --actor-num-nodes 1 --actor-num-gpus-per-node 4 --rollout-num-gpus 2 --ci-test "
    )

    if offload_train:
        runtime_args += "--offload-train "

    train_args = (
        checkpoint_args
        + rollout_args
        + parallel_args
        + grpo_args
        + optimizer_args
        + vllm_args
        + update_weight_args
        + model_args
        + runtime_args
    )
    env = {
        "VIME_ACCELERATOR": "npu",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "DISABLE_L2_CACHE": "1",
        "VLLM_USE_AOT_COMPILE": "0",
        "SPARSE_HCCL_RESULT_DIR": RESULT_DIR,
        "SPARSE_HCCL_BASELINE_PROMPT": BASELINE_PROMPT,
        "SPARSE_HCCL_BASELINE_TOKENS": os.environ.get("SPARSE_HCCL_BASELINE_TOKENS", "64"),
        "PYTHONPATH": os.pathsep.join([str(U.repo_base_dir), "/root/Megatron-LM", os.environ.get("PYTHONPATH", "")]),
    }
    if (
        os.environ.get("VIME_SCRIPT_EXTERNAL_RAY") != "1"
        and subprocess.run(
            ["ray", "status"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30
        ).returncode
    ):
        U.exec_command(
            "VIME_ACCELERATOR=npu RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1 "
            """ray start --head --num-gpus 0 --resources '{"NPU": 6}' --disable-usage-stats"""
        )
    runtime_env = shlex.quote(json.dumps({"env_vars": env}))
    model_script = shlex.quote(str(U.repo_base_dir / "scripts/models/qwen3-30B-A3B.sh"))
    U.exec_command(
        f"source {model_script} && ray job submit --address=http://127.0.0.1:8265 "
        f"--runtime-env-json={runtime_env} "
        '-- python3 tests/test_qwen3_30B_A3B_sparse_hccl_npu.py --e2e-worker "${MODEL_ARGS[@]}" '
        f"{train_args}"
    )


def main(*, offload_train=False):
    prepare()
    for proxy_var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(proxy_var, None)
    execute(offload_train=offload_train)


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _infer(url, prompt_ids, sampling_params):
    import requests

    with requests.Session() as session:
        session.trust_env = False
        models = session.get(f"{url}/v1/models", timeout=30)
        models.raise_for_status()
        response = session.post(
            f"{url}/inference/v1/generate",
            json={
                "model": models.json()["data"][0]["id"],
                "token_ids": prompt_ids,
                "sampling_params": sampling_params,
            },
            timeout=300,
        )
        response.raise_for_status()
        body = response.json()
    choices = body["choices"]
    if len(choices) != 1:
        raise AssertionError(f"Expected one generation, got {len(choices)}")
    choice = choices[0]
    tokens = choice["token_ids"]
    rows = choice["logprobs"]["content"]
    if not tokens or len(tokens) != len(rows):
        raise AssertionError("Missing generated token IDs or aligned logprobs")
    logprobs = [float(row["logprob"]) for row in rows]
    if not all(math.isfinite(value) for value in logprobs):
        raise AssertionError("Non-finite generated-token logprob")
    return {"token_ids": tokens, "logprobs": logprobs, "finish_reason": choice["finish_reason"]}


def _compare(actual, expected):
    tokens_equal = actual["token_ids"] == expected["token_ids"]
    logprobs_equal = actual["logprobs"] == expected["logprobs"]
    same_length = len(actual["logprobs"]) == len(expected["logprobs"])
    max_error = max((abs(a - b) for a, b in zip(actual["logprobs"], expected["logprobs"], strict=False)), default=0.0)
    return {
        "token_ids_equal": tokens_equal,
        "logprobs_equal": logprobs_equal,
        "finish_reason_equal": actual["finish_reason"] == expected["finish_reason"],
        "max_abs_logprob_error": max_error if same_length else None,
        "passed": tokens_equal and logprobs_equal and actual["finish_reason"] == expected["finish_reason"],
    }


def run_e2e(args):
    import ray
    import torch.distributed as dist

    from vime.backends.megatron_utils.actor import MegatronTrainRayActor
    from vime.backends.megatron_utils.hf_checkpoint_saver import (
        _copy_hf_assets,
        _raise_if_rank_zero_failed,
        _SafetensorShardWriter,
    )
    from vime.backends.vllm_utils.vllm_engine import _compute_server_args, launch_server_process
    from vime.observability.logging_utils import configure_logger, finish_tracking, init_tracking
    from vime.ray.placement_group import create_rollout_manager, create_training_models

    class OracleTrainActor(MegatronTrainRayActor):
        def _baseline_state(self):
            updater = self.weight_updater
            # Track identity and in-place writes without copying model-sized snapshots.
            return (
                id(updater._index),
                tuple(id(row.slots) for row in updater._index),
                {name: (id(t), t._version) for name, t in updater._snapshots.items()},
            )

        def sleep(self):
            updater = getattr(self, "weight_updater", None)
            if updater is not None and updater._seeded and not hasattr(self, "_seed_baseline"):
                self._seed_baseline = self._baseline_state()
            super().sleep()

        def update_weights(self):
            updater = self.weight_updater
            root = self._rank == 0
            publish = updater._publish_flush
            send_seed = updater._send_seed
            seeds = 0
            updates = 0
            started = time.monotonic()

            def observe_seed():
                nonlocal seeds
                seeds += 1
                return send_seed()

            def observe(patches):
                nonlocal updates
                publish(patches)
                updates += sum(patch.indices.numel() for patch in patches)

            send_delta = updater._send_sparse_delta
            baseline_reused = False

            def observe_delta():
                nonlocal baseline_reused
                live = updater._iterator.local_weights()
                baseline_reused = self._baseline_state() == self._seed_baseline and all(
                    row.param is live.get(row.megatron_name) and row.gather_group is dist.group.WORLD
                    for row in updater._index
                )
                return send_delta()

            if self.args.offload_train:
                updater._send_sparse_delta = observe_delta
            updater._publish_flush = observe
            updater._send_seed = observe_seed
            try:
                super().update_weights()
            finally:
                updater._publish_flush = publish
                updater._send_seed = send_seed
                if self.args.offload_train:
                    updater._send_sparse_delta = send_delta
            records = getattr(self, "_sync_records", [])
            if root:
                if updates == 0:
                    raise AssertionError("Expected a nonempty weight update")
                if seeds != (1 if not records else 0):
                    raise AssertionError("Expected one initial seed followed by sparse updates without reseeding")
            records.append(
                {
                    "weight_version": updater.weight_version,
                    "seed_calls": seeds,
                    "baseline_reused": baseline_reused,
                    "transmitted_elements": updates,
                    "elapsed_s": time.monotonic() - started,
                }
            )
            self._sync_records = records

        def sync_records(self):
            return self._sync_records

        def export_checkpoint(self, directory):
            if not self.args.offload_train:
                return self._export_checkpoint(directory)
            self.wake_up()
            try:
                return self._export_checkpoint(directory)
            finally:
                self.sleep()

        def _export_checkpoint(self, directory):
            # Full native VIME export from the frozen training model, independent of
            # sparse patches and their snapshots. Every trainer rank participates.
            path = Path(directory)
            root = dist.get_rank() == 0
            error = None
            if root:
                try:
                    path.mkdir(parents=True, exist_ok=False)
                    _copy_hf_assets(self.args.hf_checkpoint, path)
                except Exception as exc:
                    error = repr(exc)
            _raise_if_rank_zero_failed("prepare comparison checkpoint", error)
            writer = _SafetensorShardWriter(path, enabled=root)
            for number, chunk in enumerate(self.weight_updater._iterator.get_hf_weight_chunks()):
                error = None
                if root:
                    try:
                        writer.write(chunk, number)
                    except Exception as exc:
                        error = repr(exc)
                _raise_if_rank_zero_failed("write comparison checkpoint shard", error)
            error = None
            if root:
                try:
                    writer.finalize()
                except Exception as exc:
                    error = repr(exc)
            _raise_if_rank_zero_failed("finalize comparison checkpoint", error)
            return self.weight_updater.weight_version if root else None

    if args.use_critic or args.offload_rollout or args.release_train:
        raise ValueError("This comparison requires a retained actor and resident rollout engine without a critic")
    if (
        args.num_rollout != (1 if args.offload_train else 2)
        or args.actor_num_nodes != 1
        or args.actor_num_gpus_per_node != 4
        or args.rollout_num_gpus != 2
    ):
        raise ValueError("Use one offload or two resident rounds on four training plus two rollout NPUs")
    output = Path(RESULT_DIR).resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "updated-checkpoint"
    if checkpoint.exists() or (output / "comparison.json").exists():
        raise FileExistsError(f"Use a fresh SPARSE_HCCL_RESULT_DIR: {output}")
    prompt_ids = _baseline_prompt_ids(args.hf_checkpoint)
    sampling = {
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": -1,
        "seed": args.seed,
        "max_tokens": int(os.environ.get("SPARSE_HCCL_BASELINE_TOKENS", "64")),
        "logprobs": 1,
    }
    _write_json(
        output / "baseline.json",
        {"prompt": BASELINE_PROMPT, "prompt_token_ids": prompt_ids, "sampling_params": sampling},
    )
    configure_logger()
    init_tracking(args)
    startup = manager = actor = process = None
    try:
        startup = create_rollout_manager(args)
        args, pgs, manager = startup.args, startup.placements, startup.manager
        actor, _ = create_training_models(args, pgs, manager, actor_cls=OracleTrainActor)
        actor.update_weights()
        ray.get(manager.training_ready.remote())
        for rollout_id in range(args.start_rollout_id, args.num_rollout):
            data = ray.get(manager.generate.remote(rollout_id))
            ray.get(actor.async_train(rollout_id, data))
            ray.get(manager.training_completed.remote(rollout_id))
            was_paused = ray.get(manager.pause_rollout_admission.remote())
            if not args.offload_train:
                actor.clear_memory()
            actor.update_weights()
            if rollout_id + 1 < args.num_rollout:
                ray.get(manager.resume_rollout_admission.remote(was_paused))
        sync_records = ray.get([worker.sync_records.remote() for worker in actor._actor_handlers])
        _write_json(output / "sync-records.json", sync_records)
        if args.offload_train:
            for records in sync_records:
                assert [r["weight_version"] for r in records] == [1, 2]
                assert [r["seed_calls"] for r in records] == [1, 0]
                assert records[1]["baseline_reused"], "Seed snapshots, slots, or live shard bindings changed"
        ray.get(manager.health_monitoring_pause.remote())
        engines, *_ = ray.get(manager.get_updatable_engines_and_lock.remote())
        if len(engines) != 1:
            raise AssertionError("The comparison requires exactly one rollout engine")
        url = ray.get(engines[0].get_url.remote())
        version = ray.get(engines[0].get_weight_version.remote())
        export_version = ray.get(
            [worker.export_checkpoint.remote(str(checkpoint)) for worker in actor._actor_handlers]
        )[0]
        if str(version) != str(export_version):
            raise AssertionError("Inference weight version does not match the exported training model")
        # Terminate trainer workers before reference loading; process teardown
        # releases model/optimizer CPU backups and sparse baseline snapshots.
        actor.release()
        actor = None
        ray.get(engines[0].flush_cache.remote())
        actual = _infer(url, prompt_ids, sampling)
        _write_json(output / "sparse-inference.json", actual)
        ray.get(engines[0].flush_cache.remote())
        repeat = _infer(url, prompt_ids, sampling)
        if not _compare(actual, repeat)["passed"]:
            raise AssertionError("Sparse inference is not exactly repeatable on the baseline prompt")
        startup.close(failed=False)
        startup = manager = None

        # Start a fresh serving process on the same two devices and with the
        # same engine options. It loads the exported checkpoint from disk.
        reference_args = copy.deepcopy(args)
        reference_args.hf_checkpoint = str(checkpoint)
        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1", 0))
            port = reserved.getsockname()[1]
        kwargs, _ = _compute_server_args(
            reference_args,
            0,
            f"127.0.0.1:{port}",
            "127.0.0.1",
            port,
            "regular",
            None,
            base_gpu_id=int(pgs["rollout"][2][0]),
        )
        process = launch_server_process(kwargs)
        expected = _infer(f"http://127.0.0.1:{port}", prompt_ids, sampling)
        _write_json(output / "checkpoint-inference.json", expected)
        comparison = {
            "weight_version": version,
            "checkpoint": str(checkpoint),
            "inference_compared": True,
            "rounds": args.num_rollout - args.start_rollout_id,
            **_compare(actual, expected),
        }
        _write_json(output / "comparison.json", comparison)
        if not comparison["passed"]:
            raise AssertionError(f"Sparse/checkpoint token IDs or logprobs differ: {comparison}")
        print("SPARSE HCCL E2E PASS: token IDs and logprobs match exactly", flush=True)
    finally:
        from vllm.utils.system_utils import kill_process_tree

        if process is not None:
            kill_process_tree(process.pid)
            process.join(timeout=30)
        try:
            if actor is not None:
                actor.release()
        finally:
            try:
                if startup is not None:
                    startup.close(failed=False)
            finally:
                finish_tracking(args)


def test_exact_inference_comparison():
    reference = {"token_ids": [17, 25], "logprobs": [-0.25, -1.5], "finish_reason": "length"}
    assert _compare(reference, copy.deepcopy(reference))["passed"]
    for field, changed in [
        ("token_ids", [17, 26]),
        ("logprobs", [-0.25, -1.5000001]),
        ("logprobs", [-0.25]),
        ("finish_reason", "stop"),
    ]:
        candidate = {**reference, field: changed}
        assert not _compare(candidate, reference)["passed"]


@pytest.fixture
def checkpoint_dir(monkeypatch, tmp_path):
    model_dir = tmp_path / "model with spaces"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    prompt_data = tmp_path / "prompts.jsonl"
    prompt_data.touch()
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "TEST_ROOT", str(tmp_path))
    monkeypatch.setattr(module, "MODEL_DIR", str(model_dir))
    monkeypatch.setattr(module, "PROMPT_DATA", str(prompt_data))
    monkeypatch.delenv("MODEL_PATH", raising=False)
    return model_dir


@pytest.mark.unit
@pytest.mark.parametrize("override", [False, True])
def test_prepare_handles_partial_tokenizer_cache(monkeypatch, checkpoint_dir, override):
    from vime.utils.external_utils import command_utils

    model_dir = checkpoint_dir
    (model_dir / "model.safetensors").write_bytes(b"weights")
    (model_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": "model.safetensors"}}))
    (model_dir / "vocab.json").touch()
    if override:
        monkeypatch.setenv("MODEL_PATH", str(model_dir))

    downloads = []
    reads = []

    def load_tokenizer(path):
        reads.append(path)
        if not (model_dir / "tokenizer.json").exists():
            raise ValueError("incomplete tokenizer cache")
        return [1, 2]

    def exec_command(command):
        args = shlex.split(command)
        if args[:2] == ["hf", "download"]:
            downloads.append(args[2:])
            if "--force-download" in args:
                for filename in TOKENIZER_FILES:
                    (model_dir / filename).touch()

    monkeypatch.setattr(sys.modules[__name__], "_baseline_prompt_ids", load_tokenizer)
    monkeypatch.setattr(command_utils, "exec_command", exec_command)
    if override:
        with pytest.raises(ValueError, match="incomplete tokenizer cache"):
            prepare()
        assert not downloads
        assert reads == [str(model_dir)]
    else:
        prepare()
        assert downloads == [
            [MODEL_REPO, "--local-dir", str(model_dir)],
            [MODEL_REPO, *TOKENIZER_FILES, "--local-dir", str(model_dir), "--force-download"],
        ]
        assert reads == [str(model_dir)] * 2


@pytest.mark.unit
@pytest.mark.parametrize("override,download_completes", [(False, True), (False, False), (True, False)])
def test_prepare_checks_indexed_shards(monkeypatch, checkpoint_dir, override, download_completes):
    from vime.utils.external_utils import command_utils

    names = [f"model-{i:05d}-of-00016.safetensors" for i in range(1, 17)]
    index = {"weight_map": {f"weight_{i}": name for i, name in enumerate(names)}}
    (checkpoint_dir / "model.safetensors.index.json").write_text(json.dumps(index))
    for name in names[:7]:
        (checkpoint_dir / name).write_bytes(b"cached")
    (checkpoint_dir / names[7]).touch()
    if override:
        monkeypatch.setenv("MODEL_PATH", str(checkpoint_dir))
    downloads = []

    def exec_command(command):
        args = shlex.split(command)
        if args[:2] == ["hf", "download"]:
            downloads.append(args)
            if download_completes:
                for name in names[7:]:
                    (checkpoint_dir / name).write_bytes(b"downloaded")

    reads = []
    monkeypatch.setattr(command_utils, "exec_command", exec_command)
    monkeypatch.setattr(sys.modules[__name__], "_baseline_prompt_ids", reads.append)
    if download_completes:
        prepare()
        assert reads == [str(checkpoint_dir)]
    else:
        with pytest.raises(FileNotFoundError) as exc:
            prepare()
        assert ", ".join(names[7:]) in str(exc.value)
        assert not reads
    assert downloads == ([] if override else [["hf", "download", MODEL_REPO, "--local-dir", str(checkpoint_dir)]])


@pytest.mark.unit
def test_unindexed_checkpoint_requires_local_single_file(checkpoint_dir):
    shard = checkpoint_dir / "model-00001-of-00016.safetensors"
    shard.write_bytes(b"cached")
    with pytest.raises(FileNotFoundError, match=r"model\.safetensors\.index\.json"):
        _check_checkpoint_files(checkpoint_dir, managed_model=False)
    shard.rename(checkpoint_dir / "model.safetensors")
    _check_checkpoint_files(checkpoint_dir, managed_model=False)
    with pytest.raises(FileNotFoundError, match=r"model\.safetensors\.index\.json"):
        _check_checkpoint_files(checkpoint_dir, managed_model=True)


@pytest.mark.unit
@pytest.mark.parametrize("ray_running", [False, True])
@pytest.mark.parametrize("offload_train", [False, True])
def test_comparison_launcher_uses_custom_driver(monkeypatch, ray_running, offload_train):
    from vime.utils.external_utils import command_utils

    commands = []
    monkeypatch.setattr(command_utils, "exec_command", commands.append)
    monkeypatch.setattr(
        subprocess, "run", lambda *args, **kwargs: types.SimpleNamespace(returncode=0 if ray_running else 1)
    )
    monkeypatch.setenv("VIME_SCRIPT_EXTERNAL_RAY", "0")
    execute(offload_train=offload_train)
    assert len(commands) == (1 if ray_running else 2)
    if not ray_running:
        assert "ray start --head" in commands[0]
    assert "-- python3 tests/test_qwen3_30B_A3B_sparse_hccl_npu.py --e2e-worker " in commands[-1]
    assert "-- python3 train.py " not in commands[-1]
    assert "--update-weight-transport sparse_hccl" in commands[-1]
    assert "SPARSE_HCCL_RESULT_DIR" in commands[-1]
    runtime_env = next(arg for arg in shlex.split(commands[-1]) if arg.startswith("--runtime-env-json="))
    assert json.loads(runtime_env.split("=", 1)[1])["env_vars"]["CUDA_DEVICE_MAX_CONNECTIONS"] == "1"
    assert f"--num-rollout {1 if offload_train else 2} " in commands[-1]
    assert ("--offload-train " in commands[-1]) == offload_train
    assert "--use-critic" not in commands[-1]
    assert "--advantage-estimator grpo" in commands[-1]


if __name__ == "__main__":
    if "--e2e-worker" in sys.argv:
        sys.argv.remove("--e2e-worker")
        import vime.backends.megatron_utils  # noqa: F401
        from vime.utils.arguments import parse_args

        run_e2e(parse_args())
    else:
        main(offload_train="--offload-train" in sys.argv)


@pytest.mark.skipif(
    os.environ.get("VIME_RUN_NPU_FUNCTIONAL") != "1",
    reason="Requires six available NPUs and the Ascend training stack",
)
def test_qwen3_sparse_hccl_two_round_inference(monkeypatch, tmp_path):
    """Two normal training rounds followed by independent checkpoint inference."""
    monkeypatch.setattr(sys.modules[__name__], "RESULT_DIR", str(tmp_path / "normal-two-round"))
    main()
    result = json.loads((tmp_path / "normal-two-round/comparison.json").read_text())
    assert result["passed"] and result["rounds"] == 2


@pytest.mark.skipif(
    os.environ.get("VIME_RUN_NPU_FUNCTIONAL") != "1",
    reason="Requires six available NPUs and the Ascend training stack",
)
def test_qwen3_sparse_hccl_actor_offload_one_round(monkeypatch, tmp_path):
    monkeypatch.setattr(sys.modules[__name__], "RESULT_DIR", str(tmp_path))
    main(offload_train=True)
    result = json.loads((tmp_path / "comparison.json").read_text())
    assert result["passed"] and result["rounds"] == 1 and str(result["weight_version"]) == "2"

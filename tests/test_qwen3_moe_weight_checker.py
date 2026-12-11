"""Initial weight sync tests on CUDA and Ascend with toy and full-layer models."""

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path

import pytest


def prepare(directory, *, mismatch=False):
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen3MoeConfig, Qwen3MoeForCausalLM

    model_dir = directory / "qwen3-moe"
    vocab = {"<unk>": 0, "<eos>": 1, **{str(i): i + 2 for i in range(126)}}
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", eos_token="<eos>")
    config = Qwen3MoeConfig(
        vocab_size=len(tokenizer),
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        num_experts=8,
        num_experts_per_tok=2,
        max_position_embeddings=512,
        rope_theta=10000,
        tie_word_embeddings=True,
        bos_token_id=None,
        eos_token_id=tokenizer.eos_token_id,
    )
    torch.manual_seed(1234)
    model = Qwen3MoeForCausalLM(config).to(torch.bfloat16)
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    rollout_model = model_dir
    if mismatch:
        # The trainer loads the original weights. Only the serving baseline
        # differs, so a full transfer must reach comparison and report this key.
        with torch.no_grad():
            model.model.layers[0].input_layernorm.weight[0].add_(1)
        rollout_model = directory / "qwen3-moe-mismatch"
        model.save_pretrained(rollout_model)
        tokenizer.save_pretrained(rollout_model)
    return model_dir, rollout_model, write_prompts(directory)


def write_prompts(directory):
    prompts = directory / "prompts.jsonl"
    prompts.write_text('{"prompt":"1 2","label":"3"}\n{"prompt":"2 3","label":"5"}\n')
    return prompts


def smoke_training_args(train_model, rollout_model, prompts):
    return shlex.split(
        f"""
        --train-backend megatron --bf16 --actor-num-nodes 1
        --hf-checkpoint {shlex.quote(str(rollout_model))} --load {shlex.quote(str(train_model))}
        --no-load-optim --no-load-rng
        --prompt-data {shlex.quote(str(prompts))} --input-key prompt --label-key label --rm-type math
        --num-rollout 1 --rollout-batch-size 2 --n-samples-per-prompt 2 --rollout-max-response-len 16
        --global-batch-size 4 --micro-batch-size 1 --seq-length 128 --use-dynamic-batch-size --max-tokens-per-gpu 512
        --advantage-estimator grpo --optimizer adam --lr 1e-6 --lr-decay-style constant
        --attention-dropout 0 --hidden-dropout 0 --attention-backend flash --no-gradient-accumulation-fusion
        --vllm-python-executable {shlex.quote(sys.executable)} --vllm-enforce-eager --vllm-max-model-len 128
        --vllm-max-num-seqs 4 --vllm-max-num-batched-tokens 128 --vllm-kv-cache-memory 268435456
    """
    )


def runtime_revision(module):
    package = Path(module.__file__).resolve().parent
    if (package.parent / ".git").exists():
        sha = subprocess.check_output(["git", "-C", str(package.parent), "rev-parse", "HEAD"], text=True).strip()
    else:
        direct_url = metadata.distribution(module.__name__).read_text("direct_url.json")
        sha = json.loads(direct_url or "{}").get("vcs_info", {}).get("commit_id")
    return {"version": metadata.version(module.__name__), "sha": sha, "path": str(package)}


def run_training(args, *, num_devices, timeout=900):
    import ray
    import vllm

    modules = [vllm]
    ray_resources = {"num_gpus": num_devices}
    platform_args = []
    is_npu = os.environ["VIME_ACCELERATOR"] == "npu"
    if is_npu:
        import vllm_ascend

        modules.append(vllm_ascend)
        ray_resources = {"num_gpus": 0, "resources": {"NPU": num_devices}}
        platform_args = ["--vllm-additional-config", '{"weight_nz_mode":0}']

    revisions = {module.__name__: runtime_revision(module) for module in modules}
    print(f"Weight checker runtime: {json.dumps(revisions)}", flush=True)
    repo = Path(__file__).resolve().parents[1]
    # Ray reads this setting in the pytest process when creating its node.
    with pytest.MonkeyPatch.context() as monkeypatch:
        if is_npu:
            no_set_visible = "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES"
            monkeypatch.setenv(no_set_visible, os.environ.get(no_set_visible, "1"))
        with ray.init(address="local", include_dashboard=False, **ray_resources) as cluster:
            completed = subprocess.run(
                [sys.executable, str(repo / "train.py"), *args, *platform_args],
                cwd=repo,
                env={**os.environ, "RAY_ADDRESS": cluster.address_info["address"]},
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout,
            )
    print(completed.stdout, flush=True)
    return completed


@pytest.mark.system
@pytest.mark.skipif(
    os.environ.get("VIME_ACCELERATOR") not in ("cuda", "npu"), reason="requires three dedicated devices"
)
@pytest.mark.parametrize("mode", ["checker", "default", "mismatch"])
def test_managed_ep2_first_weight_update(mode):
    with tempfile.TemporaryDirectory(prefix="vime-ep2-") as tmp:
        train_model, rollout_model, prompts = prepare(Path(tmp), mismatch=mode == "mismatch")
        # Two training ranks own four experts each. A separate rollout worker
        # must receive both shards to restore its pre-reset parameter digests.
        args = """
            --actor-num-gpus-per-node 2
            --num-gpus-per-node 3 --rollout-num-gpus 1 --rollout-num-gpus-per-engine 1
            --expert-model-parallel-size 2 --expert-tensor-parallel-size 1
            --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1
            --num-layers 2 --hidden-size 256 --ffn-hidden-size 512 --num-attention-heads 4
            --group-query-attention --num-query-groups 2 --kv-channels 64 --qk-layernorm
            --swiglu --disable-bias-linear --normalization RMSNorm --norm-epsilon 1e-6
            --position-embedding-type rope --rotary-base 10000 --vocab-size 128
            --num-experts 8 --moe-layer-freq 1 --moe-ffn-hidden-size 256 --moe-router-topk 2
            --moe-grouped-gemm --moe-token-dispatcher-type alltoall --moe-router-dtype fp32
            --moe-router-score-function softmax --moe-aux-loss-coeff 0
        """
        train_args = [*smoke_training_args(train_model, rollout_model, prompts), *shlex.split(args)]
        if mode != "default":
            train_args.append("--check-weight-update-equal")
        completed = run_training(train_args, num_devices=3)

    output = completed.stdout
    if mode == "mismatch":
        assert completed.returncode > 0, "The trainer must fail on a weight mismatch"
        assert "Weight checker compare failed" in output
        assert "mismatches=['dp0:pp0:pcp0:tp0:model.layers.0.input_layernorm.weight']" in output
        assert "Weight checker phase=resume" not in output
        assert "POST /resume " not in output
        assert "POST /inference/v1/generate " not in output
        assert "step 0:" not in output
    else:
        completed.check_returncode()
        assert "step 0:" in output, "Megatron did not complete the training step"
    assert ("Weight checker passed; generation is ready" in output) == (mode == "checker")


@pytest.mark.system
@pytest.mark.skipif(
    os.environ.get("VIME_ACCELERATOR") not in ("cuda", "npu"), reason="requires eight dedicated devices"
)
def test_full_layer_first_weight_update(tmp_path):
    model_dir = os.environ.get("VIME_TEST_WEIGHT_CHECKER_MODEL")
    if not model_dir:
        pytest.skip("set VIME_TEST_WEIGHT_CHECKER_MODEL to a local Qwen3-30B-A3B checkpoint")
    model = Path(model_dir).resolve()
    config = json.loads((model / "config.json").read_text())
    assert config["model_type"] == "qwen3_moe" and config["num_hidden_layers"] == 48
    assert config["num_experts"] == 128 and config["hidden_size"] == 2048
    assert not config.get("quantization_config"), "Use the unquantized Qwen3-30B-A3B checkpoint"
    model_script = Path(__file__).resolve().parents[1] / "scripts" / "models" / "qwen3-30B-A3B.sh"
    model_args = (
        subprocess.check_output(
            ["bash", "-c", 'source "$1" && printf "%s\\0" "${MODEL_ARGS[@]}"', "bash", str(model_script)], text=True
        )
        .rstrip("\0")
        .split("\0")
    )
    prompts = write_prompts(tmp_path)
    args = """
        --actor-num-gpus-per-node 4
        --num-gpus-per-node 8 --rollout-num-gpus 4 --rollout-num-gpus-per-engine 4
        --tensor-model-parallel-size 4 --pipeline-model-parallel-size 1 --sequence-parallel
        --expert-model-parallel-size 4 --expert-tensor-parallel-size 1
        --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
        --optimizer-cpu-offload --use-precision-aware-optimizer
        --vllm-enable-expert-parallel
        --check-weight-update-equal --weight-checker-timeout 600
    """
    train_args = [*model_args, *smoke_training_args(model, model, prompts), *shlex.split(args)]
    if os.environ.get("SOC_VERSION", "").lower().startswith("ascend950"):
        train_args += ["--no-pin-cpu-params", "--no-pin-cpu-grads"]
    completed = run_training(train_args, num_devices=8, timeout=1800)
    completed.check_returncode()
    assert "Weight checker prepared engines=1 ranks=4 " in completed.stdout
    assert "Weight checker passed; generation is ready" in completed.stdout
    assert "step 0:" in completed.stdout, "Megatron did not complete the training step"


def main(argv):
    if os.environ.get("VIME_ACCELERATOR") not in ("cuda", "npu"):
        raise SystemExit("Set VIME_ACCELERATOR to cuda or npu for the weight checker tests")
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--full-model", action="store_true")
    options, pytest_args = parser.parse_known_args(argv)
    if options.full_model:
        if not os.environ.get("VIME_TEST_WEIGHT_CHECKER_MODEL"):
            hf_home = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
            model = hf_home / "models" / "Qwen3-30B-A3B"
            subprocess.run(["hf", "download", "Qwen/Qwen3-30B-A3B", "--local-dir", str(model)], check=True)
            os.environ["VIME_TEST_WEIGHT_CHECKER_MODEL"] = str(model)
        tests = [f"{__file__}::test_full_layer_first_weight_update"]
    else:
        backend_test = Path(__file__).with_name("check_weight_checker_backend.py")
        tests = [str(backend_test), f"{__file__}::test_managed_ep2_first_weight_update"]
    return pytest.main([*tests, "-q", "-rs", "-s", *pytest_args])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

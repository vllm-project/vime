"""Three-device Megatron EP2 integration test for CUDA and Ascend."""

import json
import os
import shlex
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path

import pytest


def prepare(directory):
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
    Qwen3MoeForCausalLM(config).to(torch.bfloat16).save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    prompts = directory / "prompts.jsonl"
    prompts.write_text('{"prompt":"1 2","label":"3"}\n{"prompt":"2 3","label":"5"}\n')
    return model_dir, prompts


def runtime_revision(module):
    package = Path(module.__file__).resolve().parent
    if (package.parent / ".git").exists():
        sha = subprocess.check_output(["git", "-C", str(package.parent), "rev-parse", "HEAD"], text=True).strip()
    else:
        direct_url = metadata.distribution(module.__name__).read_text("direct_url.json")
        sha = json.loads(direct_url or "{}").get("vcs_info", {}).get("commit_id")
    return {"version": metadata.version(module.__name__), "sha": sha, "path": str(package)}


@pytest.mark.system
@pytest.mark.skipif(
    os.environ.get("VIME_ACCELERATOR") not in ("cuda", "npu"), reason="requires three dedicated devices"
)
@pytest.mark.parametrize("check_weights", [True, False], ids=["checker", "default"])
def test_managed_ep2_first_weight_update(check_weights):
    import ray
    import vllm

    modules = [vllm]
    ray_resources = {"num_gpus": 3}
    platform_args = []
    if os.environ["VIME_ACCELERATOR"] == "npu":
        import vllm_ascend

        modules.append(vllm_ascend)
        ray_resources = {"num_gpus": 0, "resources": {"NPU": 3}}
        platform_args = ["--vllm-additional-config", '{"weight_nz_mode":0}']

    revisions = {module.__name__: runtime_revision(module) for module in modules}
    print(f"Managed EP2 runtime: {json.dumps(revisions)}", flush=True)

    with tempfile.TemporaryDirectory(prefix="vime-ep2-") as tmp:
        model, prompts = prepare(Path(tmp))
        # Two training ranks own four experts each. A separate rollout worker
        # must receive both shards to restore its pre-reset parameter digests.
        args = f"""
            --train-backend megatron --bf16 --actor-num-nodes 1 --actor-num-gpus-per-node 2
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
            --hf-checkpoint {shlex.quote(str(model))} --load {shlex.quote(str(model))} --no-load-optim --no-load-rng
            --prompt-data {shlex.quote(str(prompts))} --input-key prompt --label-key label --rm-type math
            --num-rollout 1 --rollout-batch-size 2 --n-samples-per-prompt 2 --rollout-max-response-len 16
            --global-batch-size 4 --micro-batch-size 1 --seq-length 128 --use-dynamic-batch-size --max-tokens-per-gpu 512
            --advantage-estimator grpo --optimizer adam --lr 1e-6 --lr-decay-style constant
            --attention-dropout 0 --hidden-dropout 0 --attention-backend flash --no-gradient-accumulation-fusion
            --vllm-python-executable {shlex.quote(sys.executable)} --vllm-enforce-eager --vllm-max-model-len 128
            --vllm-max-num-seqs 4 --vllm-max-num-batched-tokens 128 --vllm-kv-cache-memory 268435456
        """
        if check_weights:
            platform_args.append("--check-weight-update-equal")
        repo = Path(__file__).resolve().parents[1]
        with ray.init(address="local", include_dashboard=False, **ray_resources) as cluster:
            completed = subprocess.run(
                [sys.executable, str(repo / "train.py"), *shlex.split(args), *platform_args],
                cwd=repo,
                env={**os.environ, "RAY_ADDRESS": cluster.address_info["address"]},
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=900,
            )
            print(completed.stdout, flush=True)
            completed.check_returncode()
            assert ("Weight checker passed; generation is ready" in completed.stdout) == check_weights
            assert "step 0:" in completed.stdout, "Megatron did not complete the training step"


if __name__ == "__main__":
    if os.environ.get("VIME_ACCELERATOR") not in ("cuda", "npu"):
        raise SystemExit("Set VIME_ACCELERATOR to cuda or npu for the three-device EP2 test")
    if os.environ["VIME_ACCELERATOR"] == "npu":
        os.environ.setdefault("RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES", "1")
    backend_test = Path(__file__).with_name("check_weight_checker_backend.py")
    raise SystemExit(pytest.main([str(backend_test), __file__, "-q", "-rs", "-s", *sys.argv[1:]]))

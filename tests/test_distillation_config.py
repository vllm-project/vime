from types import SimpleNamespace

import pytest

from vime.backends.vllm_utils.vllm_config import VllmConfig
from vime.rollout.distillation import configure_distillation, select_teacher


def _base_args(vllm_config_path, **overrides):
    defaults = dict(
        vllm_config=str(vllm_config_path),
        hf_checkpoint="/tmp/student",
        rollout_num_gpus_per_engine=1,
        rollout_num_gpus=2,
        opd_teacher_parallelism=None,
        opd_rollout_schedule=None,
        rollout_function_path="vime.rollout.vllm_rollout.generate_rollout",
        rollout_sample_filter_path=None,
        rollout_all_samples_process_path=None,
        load_debug_rollout_data=None,
        rollout_max_context_len=8192,
        use_opd=False,
        use_critic=False,
        enable_mtp_training=False,
        allgather_cp=False,
        recompute_loss_function=False,
        use_score_centering=False,
        use_tis=False,
        rollout_data_transport="object-store",
        advantage_estimator="grpo",
        virtual_pipeline_model_parallel_size=None,
        kl_coef=0.0,
        use_kl_loss=False,
        entropy_coef=0.0,
        custom_convert_samples_to_train_data_path=None,
        use_dynamic_batch_size=True,
        custom_rm_path=None,
        rm_type=None,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _write_yaml(tmp_path, *, pd_teacher=False, extra_distill=""):
    teacher_groups = (
        "      - worker_type: prefill\n"
        "        num_gpus: 1\n"
        "        num_gpus_per_engine: 1\n"
        "        overrides:\n"
        "          model_path: /tmp/teacher_a\n"
        "      - worker_type: decode\n"
        "        num_gpus: 1\n"
        "        num_gpus_per_engine: 1\n"
        "        overrides:\n"
        "          model_path: /tmp/teacher_a\n"
        if pd_teacher
        else "      - worker_type: regular\n"
        "        num_gpus: 1\n"
        "        num_gpus_per_engine: 1\n"
        "        overrides:\n"
        "          model_path: /tmp/teacher_a\n"
    )
    cfg = tmp_path / "serving.yaml"
    cfg.write_text(
        "vllm:\n"
        "  - name: student\n"
        "    update_weights: true\n"
        "    server_groups:\n"
        "      - worker_type: regular\n"
        "        num_gpus: 1\n"
        "        num_gpus_per_engine: 1\n"
        "  - name: teacher_a\n"
        "    update_weights: false\n"
        "    server_groups:\n" + teacher_groups + "distillation:\n"
        "  transport: mooncake\n"
        "  schedule: pipeline\n"
        "  parallelism: auto\n"
        "  head:\n"
        "    prefetch: true\n"
        "    max_teachers_per_microbatch: 1\n"
        "  hidden_prefetch: true\n"
        "  teachers:\n"
        "    math: { model: teacher_a }\n" + extra_distill
    )
    return cfg


def test_configure_distillation_pipeline_and_select_teacher(tmp_path):
    cfg_path = _write_yaml(tmp_path)
    parsed = VllmConfig.from_yaml(str(cfg_path))
    assert parsed.distillation is not None
    args = _base_args(cfg_path)
    configure_distillation(args)
    assert args.full_vocab_distillation is True
    assert args.loss_type == "full_vocab_distillation"
    assert args.distill_head_mode == "prefetch"
    assert args.distill_max_teachers_per_microbatch == 1
    assert args.distill_hidden_states_prefetch is True
    assert args.opd_teacher_model_names == ["teacher_a"]
    assert args.custom_rm_path == "vime.rollout.distillation.zero_training_reward"
    assert "teacher_a" in args.distillation.key_prefixes
    assert "/" not in args.distillation.key_prefixes["teacher_a"]
    sample = SimpleNamespace(index=0, metadata={"teacher": "math"})
    assert select_teacher(sample, args.distillation) == "math"


def test_configure_distillation_allows_pd_disaggregated_teacher(tmp_path):
    cfg_path = _write_yaml(tmp_path, pd_teacher=True)
    args = _base_args(cfg_path, rollout_num_gpus=3)
    configure_distillation(args)
    assert args.opd_teacher_model_names == ["teacher_a"]
    assert args.distillation.checkpoints["math"] == "/tmp/teacher_a"


@pytest.mark.parametrize(
    "bad_kw",
    [{"use_tis": True}, {"rollout_data_transport": "straw"}],
)
def test_configure_distillation_rejects_unsupported_flags(tmp_path, bad_kw):
    cfg_path = _write_yaml(tmp_path)
    args = _base_args(cfg_path, **bad_kw)
    with pytest.raises(ValueError):
        configure_distillation(args)


def test_configure_distillation_allows_allgather_cp(tmp_path):
    cfg_path = _write_yaml(tmp_path)
    args = _base_args(cfg_path, allgather_cp=True)
    configure_distillation(args)
    assert args.full_vocab_distillation is True
    assert args.distill_hidden_states_prefetch is True


def _ensure_rollout_deps_importable(monkeypatch):
    import sys
    import types

    try:
        import ray  # noqa: F401
    except Exception:
        fake_ray = types.ModuleType("ray")
        fake_ray.ObjectRef = object
        fake_ray.remote = lambda fn=None, **_kw: fn if fn is not None else (lambda f: f)
        fake_sched = types.ModuleType("ray.util.scheduling_strategies")
        fake_sched.PlacementGroupSchedulingStrategy = object
        fake_util = types.ModuleType("ray.util")
        fake_util.scheduling_strategies = fake_sched
        fake_ray.util = fake_util
        monkeypatch.setitem(sys.modules, "ray", fake_ray)
        monkeypatch.setitem(sys.modules, "ray.util", fake_util)
        monkeypatch.setitem(sys.modules, "ray.util.scheduling_strategies", fake_sched)

    try:
        import vime.rollout.rm_hub  # noqa: F401
    except ModuleNotFoundError:
        fake_rm = types.ModuleType("vime.rollout.rm_hub")
        fake_rm.async_rm = None
        fake_rm.batched_async_rm = None
        monkeypatch.setitem(sys.modules, "vime.rollout.rm_hub", fake_rm)


def test_multimodal_mopd_routing_s0_warmup_mm_share_and_prefix_release(tmp_path, monkeypatch):
    import asyncio
    import json

    _ensure_rollout_deps_importable(monkeypatch)
    import vime.rollout.distillation as dist_mod

    teacher_a_dir = tmp_path / "teacher_a"
    teacher_b_dir = tmp_path / "teacher_b"
    for d, h in ((teacher_a_dir, 16), (teacher_b_dir, 32)):
        d.mkdir()
        (d / "config.json").write_text(json.dumps({"hidden_size": h, "torch_dtype": "bfloat16"}))

    cfg = tmp_path / "mopd.yaml"
    cfg.write_text(
        "vllm:\n"
        "  - name: student\n"
        "    update_weights: true\n"
        "    server_groups:\n"
        "      - worker_type: regular\n"
        "        num_gpus: 1\n"
        "        num_gpus_per_engine: 1\n"
        "  - name: teacher_a\n"
        "    update_weights: false\n"
        "    server_groups:\n"
        "      - worker_type: regular\n"
        "        num_gpus: 1\n"
        "        num_gpus_per_engine: 1\n"
        "        overrides:\n"
        f"          model_path: {teacher_a_dir.as_posix()}\n"
        "  - name: teacher_b\n"
        "    update_weights: false\n"
        "    server_groups:\n"
        "      - worker_type: regular\n"
        "        num_gpus: 1\n"
        "        num_gpus_per_engine: 1\n"
        "        overrides:\n"
        f"          model_path: {teacher_b_dir.as_posix()}\n"
        "distillation:\n"
        "  transport: mooncake\n"
        "  schedule: batch\n"
        "  parallelism: auto\n"
        "  teachers:\n"
        "    math: { model: teacher_a }\n"
        "    vision: { model: teacher_b }\n"
    )
    args = _base_args(
        cfg,
        rollout_num_gpus=3,
        use_aux_mm_embeds=True,
        vllm_model_routers={
            "student": ("127.0.0.1", 8000),
            "teacher_a": ("127.0.0.1", 8001),
            "teacher_b": ("127.0.0.1", 8002),
        },
    )
    configure_distillation(args)

    class _FakeTok:
        def get_vocab(self):
            return {"a": 1, "b": 2}

    monkeypatch.setattr(dist_mod, "load_tokenizer", lambda *_a, **_kw: _FakeTok())

    post_log: list[tuple[str, dict, dict]] = []
    mm_attached: list[int] = []

    class _FakeResp:
        def __init__(self, payload):
            self._payload = payload

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        def raise_for_status(self):
            pass

        async def json(self):
            return self._payload

    class _FakeSession:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        def post(self, url, json=None, headers=None):
            post_log.append((url, json or {}, headers or {}))
            if url.endswith("/v1/chat/completions/render"):
                return _FakeResp(
                    {
                        "token_ids": [10, 99, 99, 11],
                        "features": {"mm_placeholders": {"image": [{"offset": 1, "length": 2}]}},
                    }
                )
            prefix = args.distillation.key_prefixes["teacher_a" if ":8001" in url else "teacher_b"]
            salt = (json or {}).get("cache_salt", "s")
            n_toks = len((json or {}).get("token_ids", []))
            aux = [[f"{prefix}/{salt}/blk0", 0, n_toks]]
            if ":8002" in url:
                aux.append([f"{prefix}/{salt}/mm-0", 0, 2])
            return _FakeResp({"choices": [{"aux_objects": aux}], "usage": {"prompt_tokens": n_toks}})

    monkeypatch.setattr(dist_mod.aiohttp, "ClientSession", _FakeSession)

    import vime.utils.processing_utils as proc_mod

    monkeypatch.setattr(
        proc_mod,
        "build_multimodal_messages",
        lambda prompt, mm_inputs: (
            [{"role": "user", "content": [{"type": "text", "text": prompt}]}] if mm_inputs else None
        ),
    )
    import vime.utils.mm_embeds as mm_mod

    monkeypatch.setattr(
        mm_mod,
        "attach_aux_mm_embeds",
        lambda sample, aux_objects, **_kw: mm_attached.append(sample.index) or True,
    )

    removed_prefixes: list[str] = []

    class _FakeStore:
        def remove_prefix(self, prefix):
            removed_prefixes.append(prefix)
            return 1

    monkeypatch.setattr(dist_mod, "get_process_aux_object_store", lambda *_a, **_kw: _FakeStore())

    scorer = dist_mod.TeacherScorer(args)
    samples = [
        SimpleNamespace(
            index=0,
            group_index=0,
            tokens=[1, 2, 3, 4],
            response_length=2,
            remove_sample=False,
            metadata={"teacher": "math"},
            prompt="p",
            multimodal_inputs=None,
        ),
        SimpleNamespace(
            index=1,
            group_index=0,
            tokens=[1, 2, 5, 6],
            response_length=2,
            remove_sample=False,
            metadata={"teacher": "math"},
            prompt="p",
            multimodal_inputs=None,
        ),
        SimpleNamespace(
            index=2,
            group_index=1,
            tokens=[10, 99, 99, 11, 12, 13],
            response_length=2,
            remove_sample=False,
            metadata={"teacher": "vision"},
            prompt="describe",
            multimodal_inputs={"images": ["fake_img"]},
            multimodal_train_inputs={},
        ),
    ]
    scorer.score(rollout_id=7, samples=samples)

    # Verify sibling cache_salt sharing for group 0 and multimodal render + placeholder alignment for vision teacher.
    gen_posts = [(u, b, h) for u, b, h in post_log if u.endswith("/inference/v1/generate")]
    render_posts = [(u, b, h) for u, b, h in post_log if u.endswith("/v1/chat/completions/render")]
    assert len(gen_posts) == 3
    assert len(render_posts) == 1
    assert ":8002" in render_posts[0][0]
    vision_gen = next(b for u, b, _ in gen_posts if ":8002" in u)
    assert vision_gen["token_ids"] == [10, 99, 99, 11, 12]
    assert vision_gen["features"]["mm_placeholders"]["image"] == [{"offset": 1, "length": 2}]
    assert vision_gen["cache_salt"] == "r7-g1"
    math_salts = [b["cache_salt"] for u, b, _ in gen_posts if ":8001" in u]
    assert math_salts == ["r7-g0", "r7-g0"]
    assert mm_attached == [2]
    assert all(s.teacher_hidden_states is not None for s in samples)

    # Verify single-RPC remove_prefix cleanup per teacher prefix.
    released_scopes = scorer.release(7)
    assert released_scopes == 2
    assert sorted(removed_prefixes) == sorted(
        f"{p}/r7-" for p in (args.distillation.key_prefixes["teacher_a"], args.distillation.key_prefixes["teacher_b"])
    )
    assert asyncio.iscoroutinefunction(dist_mod.zero_training_reward)


def test_server_group_placement_injects_teacher_aux_output_config(tmp_path, monkeypatch):
    _ensure_rollout_deps_importable(monkeypatch)
    from vime.backends.vllm_utils.engine_group import ServerGroupPlacement
    from vime.backends.vllm_utils.vllm_config import ServerGroupConfig

    cfg_path = _write_yaml(tmp_path)
    args = _base_args(cfg_path, num_gpus_per_node=8, offload_rollout=False)
    configure_distillation(args)

    placement = ServerGroupPlacement(args=args, pg=(None, [], []), rollout_pg_offset=0, megatron_num_gpus=0)
    student_group = placement.create(
        ServerGroupConfig(worker_type="regular", num_gpus=1, num_gpus_per_engine=1),
        "127.0.0.1",
        8000,
        model_name="student",
        update_weights=True,
    )
    teacher_group = placement.create(
        ServerGroupConfig(
            worker_type="regular", num_gpus=1, num_gpus_per_engine=1, overrides={"model_path": "/tmp/teacher_a"}
        ),
        "127.0.0.1",
        8001,
        model_name="teacher_a",
        update_weights=False,
    )

    assert "aux_output_config" not in student_group.vllm_overrides
    assert teacher_group.vllm_overrides["enable_prefix_caching"] is True
    assert teacher_group.vllm_overrides["prefix_caching_hash_algo"] == "sha256"
    aux_cfg = teacher_group.vllm_overrides["aux_output_config"]
    assert aux_cfg["enable_return_hidden_states"] is True
    assert aux_cfg["enable_return_routed_experts"] is False
    assert aux_cfg["object_key_prefix"] == args.distillation.key_prefixes["teacher_a"]
    assert aux_cfg["object_store"] == "mooncake"

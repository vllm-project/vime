"""Unit & closure tests for GLM5-next AuxOutput mm_embeds training consumer."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vime.utils.mm_embeds import (
    attach_aux_mm_embeds,
    extract_mm_aux_objects,
    is_mm_embeds_aux_key,
)
from vime_plugins.models.glm5_next.model import Glm5NextModel


class _FakeObjectStore:
    def __init__(self) -> None:
        self.data: dict[str, bytes] = {}
        self.get_calls: list[str] = []
        self.get_batch_calls: list[list[str]] = []

    def put(self, key: str, data: bytes) -> None:
        self.data[key] = bytes(data)

    def get(self, key: str) -> bytes | None:
        self.get_calls.append(key)
        return self.data.get(key)

    def get_batch(self, keys: list[str]) -> list[bytes | None]:
        self.get_batch_calls.append(list(keys))
        return [self.data.get(k) for k in keys]

    def remove(self, keys: list[str]) -> None:
        for k in keys:
            self.data.pop(k, None)

    def remove_prefix(self, prefix: str) -> None:
        for k in [k for k in self.data if k.startswith(prefix)]:
            self.data.pop(k, None)


class _DummyEmbedding(torch.nn.Module):
    def __init__(self, vocab: int, hidden: int) -> None:
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, hidden)

    def forward(self, input_ids, position_ids=None):
        # Match Megatron GPTModel embedding layout: [seq_len, batch, hidden]
        return self.emb(input_ids).transpose(0, 1).contiguous()


class _DummyLanguageModel(torch.nn.Module):
    def __init__(self, vocab: int, hidden: int, cp_group=None) -> None:
        super().__init__()
        self.embedding = _DummyEmbedding(vocab, hidden)
        self.pg_collection = SimpleNamespace(cp=cp_group)
        self.captured_decoder_input: torch.Tensor | None = None

    def forward(
        self,
        *,
        input_ids,
        position_ids=None,
        attention_mask=None,
        decoder_input=None,
        labels=None,
        packed_seq_params=None,
        loss_mask=None,
        **kwargs,
    ):
        self.captured_decoder_input = decoder_input
        return decoder_input


class _FakeVisual(torch.nn.Module):
    def __init__(self, hidden: int, *, fail_if_called: bool = False) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(8, hidden, bias=False)
        self.calls = 0
        self.fail_if_called = fail_if_called

    def forward(self, pixel_values, grid_thw=None):
        self.calls += 1
        if self.fail_if_called:
            raise AssertionError("self.model.visual must be skipped when mm_embeds is provided")
        return SimpleNamespace(pooler_output=self.proj(pixel_values))


def _make_stub_glm5_model(
    hidden: int = 32,
    image_token_id: int = 99,
    video_token_id: int = 98,
    cp_group=None,
) -> Glm5NextModel:
    model = object.__new__(Glm5NextModel)
    torch.nn.Module.__init__(model)
    model.pre_process = True
    model.post_process = True
    model.image_token_id = image_token_id
    model.video_token_id = video_token_id
    model.language_model = _DummyLanguageModel(vocab=128, hidden=hidden, cp_group=cp_group)
    model.model = torch.nn.Module()
    model.model.visual = _FakeVisual(hidden)
    return model


def test_extract_mm_aux_objects_filters_and_sorts():
    aux = [
        ("job/grp0/block-0", 0, 640),
        ("job/@none/mm-img1", 300, 556),
        ("job/@none/mm-img0", 10, 266),
        ("job/@none/tail-1", 640, 700),
    ]
    assert is_mm_embeds_aux_key("job/@none/mm-abc")
    assert not is_mm_embeds_aux_key("job/@none/block-0")
    assert extract_mm_aux_objects(aux) == [
        ("job/@none/mm-img0", 10, 266),
        ("job/@none/mm-img1", 300, 556),
    ]


def test_splice_aux_response_spans_skips_mm_keys_even_at_prompt_boundary():
    hidden_states = pytest.importorskip("vime.utils.hidden_states")
    aux = [
        ("job/@none/mm-img0", 10, 20),  # ends right at prompt_len=20 (> start_pos=19)
        ("job/@none/block-0", 0, 20),
        ("job/@none/tail-1", 20, 25),
    ]
    spans = hidden_states.splice_aux_response_spans(aux, start_pos=19, response_length=6)
    assert spans == [
        ("job/@none/block-0", 19, 20),
        ("job/@none/tail-1", 20, 25),
    ]


def test_attach_aux_mm_embeds_batch_read_sibling_cache_and_releaser():
    from vllm.distributed.aux_output_connector.object_store import (
        AuxSampleReleaser,
        _serialize_object,
        mm_embeds_fields,
    )

    store = _FakeObjectStore()
    img0 = torch.randn(4, 32, dtype=torch.bfloat16)
    img1 = torch.randn(4, 32, dtype=torch.bfloat16)
    k0 = "job/grp0/mm-h0"
    k1 = "job/grp0/mm-h1"
    store.put(k0, _serialize_object(mm_embeds_fields(img0), {}))
    store.put(k1, _serialize_object(mm_embeds_fields(img1), {}))

    # Out-of-order aux_objects + token block entry
    aux = [
        (k1, 10, 14),
        ("job/@none/block-0", 0, 20),
        (k0, 2, 6),
    ]

    releaser = AuxSampleReleaser(store, key_prefix="job", cache_salt="grp0", num_samples=2, num_shared_tokens=20)
    releaser.add("s0", aux)
    releaser.add("s1", aux)

    t_cache: dict[str, torch.Tensor] = {}
    c_cache: dict[tuple[tuple[str, int, int], ...], torch.Tensor] = {}
    s0 = SimpleNamespace(multimodal_train_inputs={"pixel_values": torch.zeros(8, 8), "image_grid_thw": torch.ones(2, 3)})
    s1 = SimpleNamespace(multimodal_train_inputs={"pixel_values": torch.zeros(8, 8), "image_grid_thw": torch.ones(2, 3)})

    assert attach_aux_mm_embeds(s0, aux, store=store, tensor_cache=t_cache, concat_cache=c_cache)
    assert len(store.get_batch_calls) == 1
    assert store.get_batch_calls[0] == [k0, k1]
    assert "pixel_values" not in s0.multimodal_train_inputs
    # grid_thw is preserved by default for mRoPE models (e.g. Qwen3.5-VL); drop_grid_thw=True removes it
    assert "image_grid_thw" in s0.multimodal_train_inputs
    assert torch.equal(s0.multimodal_train_inputs["mm_embeds"], torch.cat([img0, img1], dim=0))

    # Second sibling sharing identical mm-* keys hits decoded-tensor cache with 0 store calls and zero-copy tensor reuse!
    assert attach_aux_mm_embeds(s1, aux, store=store, tensor_cache=t_cache, concat_cache=c_cache, drop_grid_thw=True)
    assert len(store.get_batch_calls) == 1
    assert "image_grid_thw" not in s1.multimodal_train_inputs
    assert s1.multimodal_train_inputs["mm_embeds"] is s0.multimodal_train_inputs["mm_embeds"]

    releaser.release("s0")
    assert k0 in store.data and k1 in store.data  # still referenced by s1
    releaser.release("s1")
    assert len(store.data) == 0  # 0 leaked keys


def test_glm5_next_forward_mm_embeds_matches_visual_and_skips_encoder():
    torch.manual_seed(0)
    model = _make_stub_glm5_model(hidden=32, image_token_id=99)
    # 12 tokens total: 4 image tokens at [2..6) and 2 image tokens at [8..10)
    input_ids = torch.tensor([[1, 2, 99, 99, 99, 99, 3, 4, 99, 99, 5, 6]], dtype=torch.long)
    pixel_values = torch.randn(6, 8)
    image_grid_thw = torch.tensor([[1, 2, 2], [1, 1, 2]], dtype=torch.long)
    packed = SimpleNamespace(cu_seqlens_q=torch.tensor([0, 12], dtype=torch.int32))

    # Baseline path: runs self.model.visual
    out_visual = model(
        input_ids=input_ids,
        packed_seq_params=packed,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
    )
    assert model.model.visual.calls == 1

    # Precomputed path: skips self.model.visual completely
    precomputed = model.model.visual.proj(pixel_values).detach()
    model.model.visual.fail_if_called = True
    out_mm = model(
        input_ids=input_ids,
        packed_seq_params=packed,
        mm_embeds=precomputed,
    )
    assert torch.equal(out_mm, out_visual)

    # Also accepts list[Tensor] (multi-sample unconcatenated path)
    out_mm_list = model(
        input_ids=input_ids,
        packed_seq_params=packed,
        mm_embeds=[precomputed[:4], precomputed[4:]],
    )
    assert torch.equal(out_mm_list, out_visual)


def test_glm5_next_forward_mm_embeds_cp2_slicing_parity(monkeypatch):
    import vime_plugins.models.glm5_next.model as glm5_mod

    torch.manual_seed(7)
    full_ids = torch.tensor([[1, 99, 99, 2, 3, 99, 99, 99, 4, 99, 5, 6]], dtype=torch.long)
    packed = SimpleNamespace(cu_seqlens_q=torch.tensor([0, 12], dtype=torch.int32))
    mm_embeds = torch.randn(6, 32)

    # Full sequence reference (CP=1)
    ref_model = _make_stub_glm5_model(hidden=32, image_token_id=99, cp_group=None)
    ref_model.model.visual.fail_if_called = True
    full_out = ref_model(input_ids=full_ids, packed_seq_params=packed, mm_embeds=mm_embeds)

    # Simulate CP=2 allgather layout: rank 0 owns [0:6], rank 1 owns [6:12]
    monkeypatch.setattr(
        glm5_mod,
        "gather_from_sequence_parallel_region",
        lambda local_t, group=None: full_ids.t().contiguous(),
    )

    for rank, (start, end) in enumerate(((0, 6), (6, 12))):
        cp_group = SimpleNamespace(size=lambda: 2, rank=lambda r=rank: r)
        cp_model = _make_stub_glm5_model(hidden=32, image_token_id=99, cp_group=cp_group)
        cp_model.language_model.embedding.load_state_dict(ref_model.language_model.embedding.state_dict())
        cp_model.model.visual.fail_if_called = True
        local_out = cp_model(
            input_ids=full_ids[:, start:end],
            packed_seq_params=packed,
            mm_embeds=mm_embeds,
        )
        assert torch.equal(local_out, full_out[start:end])


def test_glm5_next_mm_embeds_token_count_mismatch_raises():
    model = _make_stub_glm5_model(hidden=32, image_token_id=99)
    model.model.visual.fail_if_called = True
    input_ids = torch.tensor([[1, 99, 99, 2]], dtype=torch.long)
    packed = SimpleNamespace(cu_seqlens_q=torch.tensor([0, 4], dtype=torch.int32))
    with pytest.raises(ValueError, match="token/features mismatch"):
        model(input_ids=input_ids, packed_seq_params=packed, mm_embeds=torch.randn(3, 32))


def test_group_decoded_tensor_cache_zero_copy_and_sub_half_ms_sibling_hit():
    import time
    from vllm.distributed.aux_output_connector.object_store import (
        _serialize_object,
        mm_embeds_fields,
    )
    from vime.utils.mm_embeds import attach_and_release_group_mm_embeds

    store = _FakeObjectStore()
    # Realistic 256 x 4096 bf16 = 2 MiB image embeddings x 2 images = 4 MiB per prompt
    img0 = torch.randn(256, 4096, dtype=torch.bfloat16)
    img1 = torch.randn(256, 4096, dtype=torch.bfloat16)
    k0, k1 = "job/grp_fast/mm-0", "job/grp_fast/mm-1"
    store.put(k0, _serialize_object(mm_embeds_fields(img0), {}))
    store.put(k1, _serialize_object(mm_embeds_fields(img1), {}))
    aux = [(k0, 10, 266), (k1, 270, 526)]

    # 8 siblings sharing the same prompt
    group = [
        SimpleNamespace(
            status="completed",
            metadata={"aux_objects": aux},
            multimodal_train_inputs={"pixel_values": torch.zeros(4, 8)},
        )
        for _ in range(8)
    ]
    t0 = time.perf_counter()
    attached, released = attach_and_release_group_mm_embeds(group, store=store, release_after_load=True)
    dt_total = time.perf_counter() - t0
    assert attached == 8
    assert released == 2
    # Only ONE batch fetch for all 8 siblings, and 0 keys left after release!
    assert len(store.get_batch_calls) == 1
    assert len(store.data) == 0
    # All 8 siblings share the EXACT SAME underlying CPU Tensor storage (1/8 Host RAM!)
    ref_tensor = group[0].multimodal_train_inputs["mm_embeds"]
    for s in group[1:]:
        assert s.multimodal_train_inputs["mm_embeds"] is ref_tensor
        assert "pixel_values" not in s.multimodal_train_inputs
    # Measure pure sibling hit latency (< 0.5 ms per sibling!)
    t_cache = {k0: img0, k1: img1}
    c_cache: dict[tuple[tuple[str, int, int], ...], torch.Tensor] = {}
    extra_s0 = SimpleNamespace(multimodal_train_inputs={"pixel_values": torch.zeros(1)})
    extra_s1 = SimpleNamespace(multimodal_train_inputs={"pixel_values": torch.zeros(1)})
    assert attach_aux_mm_embeds(extra_s0, aux, store=store, tensor_cache=t_cache, concat_cache=c_cache)
    t_hit0 = time.perf_counter()
    assert attach_aux_mm_embeds(extra_s1, aux, store=store, tensor_cache=t_cache, concat_cache=c_cache)
    dt_hit_ms = (time.perf_counter() - t_hit0) * 1000.0
    assert extra_s1.multimodal_train_inputs["mm_embeds"] is extra_s0.multimodal_train_inputs["mm_embeds"]
    assert dt_hit_ms < 0.5, f"Sibling hit too slow: {dt_hit_ms:.3f} ms"
    _ = dt_total


def test_mixed_image_video_audio_unified_cp_injection_glm5_and_qwen3_5_vl(monkeypatch):
    import vime_plugins.models.glm5_next.model as glm5_mod
    from vime.utils.mm_embeds import inject_precomputed_mm_embeds
    from vime_plugins.models.qwen3_5_vl import Qwen3_5VLModel

    torch.manual_seed(42)
    IMG_ID, VID_ID, AUD_ID = 99, 98, 97
    # Prompt with interleaved Image + Video + Audio placeholders (total 7 mm tokens, 14 total tokens)
    full_ids = torch.tensor(
        [[1, IMG_ID, IMG_ID, 2, VID_ID, VID_ID, VID_ID, 3, AUD_ID, AUD_ID, 4, 5, 6, 7]],
        dtype=torch.long,
    )
    mm_embeds = torch.randn(7, 32)
    packed = SimpleNamespace(cu_seqlens_q=torch.tensor([0, 14], dtype=torch.int32))

    # 1) Glm5NextModel with mixed image+video+audio single mm_embeds under CP=1 & CP=2
    ref_glm = _make_stub_glm5_model(hidden=32, image_token_id=IMG_ID, video_token_id=VID_ID)
    ref_glm.audio_token_id = AUD_ID
    ref_glm.model.visual = None  # simulates --use-aux-mm-embeds skipping visual instantiation!
    full_out_glm = ref_glm(input_ids=full_ids, packed_seq_params=packed, mm_embeds=mm_embeds)

    monkeypatch.setattr(
        glm5_mod,
        "gather_from_sequence_parallel_region",
        lambda local_t, group=None: full_ids.t().contiguous(),
    )
    for rank, (start, end) in enumerate(((0, 7), (7, 14))):
        cp_group = SimpleNamespace(size=lambda: 2, rank=lambda r=rank: r)
        cp_glm = _make_stub_glm5_model(hidden=32, image_token_id=IMG_ID, video_token_id=VID_ID, cp_group=cp_group)
        cp_glm.audio_token_id = AUD_ID
        cp_glm.model.visual = None
        cp_glm.language_model.embedding.load_state_dict(ref_glm.language_model.embedding.state_dict())
        local_out = cp_glm(input_ids=full_ids[:, start:end], packed_seq_params=packed, mm_embeds=mm_embeds)
        assert torch.equal(local_out, full_out_glm[start:end])

    # 2) Qwen3_5VLModel with real zigzag CP (get_packed_cp_local_indices) and visual=None!
    from vime_plugins.models.qwen3_5_vl import get_packed_cp_local_indices

    # Sequence length 16 (divisible by 2*CP=4 for real zigzag CP=2!)
    full_ids_q = torch.tensor(
        [[1, IMG_ID, IMG_ID, 2, VID_ID, VID_ID, VID_ID, 3, AUD_ID, AUD_ID, 4, 5, 6, 7, 8, 9]],
        dtype=torch.long,
    )
    cu_q = torch.tensor([0, 16], dtype=torch.int32)
    qwen = object.__new__(Qwen3_5VLModel)
    torch.nn.Module.__init__(qwen)
    qwen.model = torch.nn.Module()
    qwen.model.visual = None  # --use-aux-mm-embeds skips vision model instantiation!
    qwen.language_model = _DummyLanguageModel(vocab=128, hidden=32)
    qwen.image_token_id = IMG_ID
    qwen.video_token_id = VID_ID
    qwen.audio_token_id = AUD_ID
    qwen.config = SimpleNamespace(sequence_parallel=False)

    full_qwen = qwen._inject_vision_embeddings(
        full_ids_q,
        full_ids_q,
        cu_q,
        None,
        None,
        None,
        None,
        None,
        mm_embeds=mm_embeds,
    )
    for rank in (0, 1):
        cp_group = SimpleNamespace(size=lambda: 2, rank=lambda r=rank: r)
        idx = get_packed_cp_local_indices(cu_q, 2, rank, full_ids_q.device)
        local_qwen = qwen._inject_vision_embeddings(
            full_ids_q[:, idx],
            full_ids_q,
            cu_q,
            cp_group,
            None,
            None,
            None,
            None,
            mm_embeds=mm_embeds,
        )
        assert torch.equal(local_qwen, full_qwen[idx])

    # Direct helper check for bsh layout + empty local slice
    base_embeds = torch.randn(1, 16, 32)
    empty_idx = torch.tensor([10, 11, 12, 13], dtype=torch.long)
    out_empty = inject_precomputed_mm_embeds(
        base_embeds[:, empty_idx, :].clone(),
        full_ids_q[:, empty_idx],
        full_ids_q,
        token_ids=(IMG_ID, VID_ID, AUD_ID),
        mm_embeds=mm_embeds,
        local_indices=empty_idx,
        layout="bsh",
    )
    assert torch.equal(out_empty, base_embeds[:, empty_idx, :])


def test_chaos_dropped_marker_graceful_fallback_and_partial_abort_zero_leak():
    from vllm.distributed.aux_output_connector.object_store import (
        _serialize_object,
        mm_embeds_fields,
    )
    from vime.utils.mm_embeds import attach_and_release_group_mm_embeds

    # 1) Mooncake full / eviction (.dropped marker): must NOT hang or crash when fallback_on_error=True,
    #    must preserve pixel_values so training falls back gracefully to self.model.visual!
    store_drop = _FakeObjectStore()
    k_drop = "job/grp_drop/mm-evicted"
    store_drop.put(f"{k_drop}.dropped", b"the object store was full")
    px = torch.randn(4, 8)
    sample_drop = SimpleNamespace(
        status="completed",
        metadata={"aux_objects": [(k_drop, 0, 4)]},
        multimodal_train_inputs={"pixel_values": px},
    )
    ok = attach_aux_mm_embeds(
        sample_drop,
        [(k_drop, 0, 4)],
        store=store_drop,
        timeout_s=0.1,
        fallback_on_error=True,
    )
    assert ok is False
    assert "mm_embeds" not in sample_drop.multimodal_train_inputs
    assert sample_drop.multimodal_train_inputs["pixel_values"] is px

    # 2) Partial group ABORTED: 2 completed + 2 aborted samples in the same group
    #    must still attach completed samples AND cleanly delete ALL scoped mm-* keys (0 leaks)!
    store_abort = _FakeObjectStore()
    img = torch.randn(4, 32, dtype=torch.bfloat16)
    k_ok = "job/grp_abort/mm-0"
    store_abort.put(k_ok, _serialize_object(mm_embeds_fields(img), {}))
    aux = [(k_ok, 2, 6)]
    s_done0 = SimpleNamespace(status="completed", metadata={"aux_objects": aux}, multimodal_train_inputs={"pixel_values": px})
    s_done1 = SimpleNamespace(status="completed", metadata={"aux_objects": aux}, multimodal_train_inputs={"pixel_values": px})
    s_abort0 = SimpleNamespace(status="aborted", metadata={"aux_objects": aux}, multimodal_train_inputs={})
    s_abort1 = SimpleNamespace(status="aborted", metadata={}, multimodal_train_inputs={})

    attached, released = attach_and_release_group_mm_embeds(
        [s_done0, s_done1, s_abort0, s_abort1],
        store=store_abort,
        release_after_load=True,
        fallback_on_error=True,
    )
    assert attached == 2
    assert released == 1
    assert torch.equal(s_done0.multimodal_train_inputs["mm_embeds"], img)
    assert s_done1.multimodal_train_inputs["mm_embeds"] is s_done0.multimodal_train_inputs["mm_embeds"]
    assert "mm_embeds" not in s_abort0.multimodal_train_inputs
    assert len(store_abort.data) == 0, f"Leaked keys on partial abort: {store_abort.data.keys()}"


def test_skip_cpu_processor_avoids_hf_processor_call():
    from vime.rollout.vllm_rollout import _prepare_prompt_ids

    class _ExplodingProcessor:
        def __call__(self, *args, **kwargs):
            raise AssertionError("CPU multimodal processor must be skipped when skip_mm_cpu_processor=True")

    class _DummyTokenizer:
        def encode(self, text, add_special_tokens=False):
            return [1, 2, 3]

    sample_mm = SimpleNamespace(
        prompt=[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "hi"}]}],
        tokens=[],
        multimodal_inputs={"images": [object()]},
        multimodal_train_inputs=None,
    )
    ids = _prepare_prompt_ids(sample_mm, _DummyTokenizer(), _ExplodingProcessor(), skip_mm_cpu_processor=True)
    assert ids == []
    assert sample_mm.multimodal_train_inputs is None


def test_vime_cp_on_demand_hidden_states_and_routed_experts():
    import numpy as np
    from vllm.distributed.aux_output_connector.object_store import (
        AuxObjectWriter,
        AuxRowsMisaligned,
    )
    from vime.utils.aux_cp import (
        load_cp_aux_hidden_states_batch,
        load_cp_aux_routed_experts_batch,
    )

    class _CountingStore:
        def __init__(self) -> None:
            self.objects: dict[str, bytes] = {}
            self.fetched: list[str] = []

        def put_batch(self, keys, values) -> None:
            for k, v in zip(keys, values, strict=True):
                self.objects[k] = bytes(v)

        def get(self, key: str) -> bytes | None:
            self.fetched.append(key)
            return self.objects.get(key)

        def get_batch(self, keys):
            self.fetched.extend(keys)
            return [self.objects.get(k) for k in keys]

        def remove(self, keys) -> None:
            for k in keys:
                self.objects.pop(k, None)

        def remove_prefix(self, prefix: str) -> None:
            for k in [key for key in self.objects if key.startswith(prefix)]:
                del self.objects[k]

        def close(self) -> None:
            pass

    store = _CountingStore()
    writer = AuxObjectWriter(store, timeout_s=5.0)
    seq_len, obs, hidden = 32, 4, 8
    rng = np.random.default_rng(7)
    hs = rng.integers(-500, 500, size=(seq_len, hidden), dtype=np.int16)
    re_arr = rng.integers(0, 16, size=(seq_len, 2, 2), dtype=np.uint8)
    tids = np.arange(100, 100 + seq_len, dtype=np.int32)
    spans = [("job/g/mm-0", 0, 4)]  # mixed with an mm-* entry that must be filtered out
    batch = []
    for bi in range(seq_len // obs):
        st, en = bi * obs, (bi + 1) * obs
        k = f"job/g/b{bi}"
        batch.append(
            (
                k,
                {"hidden_states": hs[st:en], "routed_experts": re_arr[st:en], "token_ids": tids[st:en]},
                {"start": str(st), "hidden_states_dtype": "bfloat16"},
            )
        )
        spans.append((k, st, en))
    writer.put(batch)
    with writer._cond:
        while writer._pending or writer._in_flight:
            writer._cond.wait(0.01)
    writer.close()

    # CP=4 Zigzag rank 0 -> [0, 4) & [28, 32) -> strictly 2/8 objects fetched!
    res_hs = load_cp_aux_hidden_states_batch(
        [spans],
        seq_lens=[seq_len],
        cp_rank=0,
        cp_size=4,
        zigzag=True,
        expected_token_ids_list=[tids],
        store=store,
    )
    assert set(store.fetched) == {"job/g/b0", "job/g/b7"}
    exp_hs = np.concatenate([hs[0:4], hs[28:32]], axis=0)
    np.testing.assert_array_equal(res_hs[0][0].view(torch.int16).numpy(), exp_hs)

    # CP=4 Contiguous rank 2 -> [16, 24) -> strictly 2/8 objects fetched for R3!
    store.fetched.clear()
    res_r3 = load_cp_aux_routed_experts_batch(
        [spans],
        seq_lens=[seq_len],
        cp_rank=2,
        cp_size=4,
        zigzag=False,
        expected_token_ids_list=[tids],
        store=store,
    )
    assert set(store.fetched) == {"job/g/b4", "job/g/b5"}
    np.testing.assert_array_equal(res_r3[0][0].numpy(), re_arr[16:24])

    # Misaligned token ID triggers AuxRowsMisaligned
    bad_tids = tids.copy()
    bad_tids[0] = 999999
    with pytest.raises(AuxRowsMisaligned):
        load_cp_aux_hidden_states_batch(
            [spans],
            seq_lens=[seq_len],
            cp_rank=0,
            cp_size=4,
            zigzag=True,
            expected_token_ids_list=[bad_tids],
            store=store,
        )

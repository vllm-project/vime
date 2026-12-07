"""Unit & closure tests for GLM5-next AuxOutput mm_embeds training consumer."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vime.utils.mm_embeds import (
    attach_aux_mm_embeds,
    extract_mm_aux_objects,
    is_mm_embeds_aux_key,
    load_mm_embeds_from_aux_objects,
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

    releaser = AuxSampleReleaser(
        store, key_prefix="job", cache_salt="grp0", num_samples=2, num_shared_tokens=20
    )
    releaser.add("s0", aux)
    releaser.add("s1", aux)

    cache: dict[str, bytes] = {}
    s0 = SimpleNamespace(
        multimodal_train_inputs={"pixel_values": torch.zeros(8, 8), "image_grid_thw": torch.ones(2, 3)}
    )
    s1 = SimpleNamespace(
        multimodal_train_inputs={"pixel_values": torch.zeros(8, 8), "image_grid_thw": torch.ones(2, 3)}
    )

    assert attach_aux_mm_embeds(s0, aux, store=store, object_cache=cache)
    assert len(store.get_batch_calls) == 1
    assert store.get_batch_calls[0] == [k0, k1]
    assert "pixel_values" not in s0.multimodal_train_inputs
    assert "image_grid_thw" not in s0.multimodal_train_inputs
    assert torch.equal(s0.multimodal_train_inputs["mm_embeds"], torch.cat([img0, img1], dim=0))

    # Second sibling sharing identical mm-* keys hits local object_cache with 0 store calls!
    assert attach_aux_mm_embeds(s1, aux, store=store, object_cache=cache)
    assert len(store.get_batch_calls) == 1
    assert torch.equal(s1.multimodal_train_inputs["mm_embeds"], s0.multimodal_train_inputs["mm_embeds"])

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
    with pytest.raises(ValueError, match="image token/features mismatch"):
        model(input_ids=input_ids, packed_seq_params=packed, mm_embeds=torch.randn(3, 32))

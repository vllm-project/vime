from __future__ import annotations


import pytest
import torch

from vime.speculative_training.backends import dspark
from vime.speculative_training.backends.dspark import (
    collate_dspark_samples,
    compute_dspark_loss,
    dspark_trainer_kwargs,
    sync_speculator_lm_heads,
)
from vime.speculative_training.feature_schema import DraftFeatureSample


class _FakeAccel:
    """Minimal stand-in for vime.utils.accelerator.Accelerator."""

    def __init__(self, device_type="cpu", backend="gloo", index=0):
        self.device_type = device_type
        self.communication_backend_name = backend
        self._index = index

    def device(self, index=None):
        import torch

        if self.device_type == "cpu":
            return torch.device("cpu")
        return torch.device(self.device_type, self._index if index is None else index)

    def current_device(self):
        return self._index


def _fake_accel(device_type="cpu", backend="gloo"):
    return lambda: _FakeAccel(device_type, backend)


def _sample(sample_id: str, offset: int = 0) -> DraftFeatureSample:
    rows = 10
    positions = torch.arange(offset, offset + rows)
    return DraftFeatureSample(
        input_ids=torch.arange(10, 10 + rows),
        loss_mask=torch.tensor([0] + [1] * (rows - 1), dtype=torch.float32),
        position_ids=positions,
        aux_hidden_states=torch.randn(rows, 6),
        final_hidden_states=torch.randn(rows, 2),
        rollout_id=1,
        target_weight_version="4",
        original_sample_id=sample_id,
        prompt_length=1,
        response_length=rows - 1,
        window_start=offset,
        window_end=offset + rows,
        aux_layer_ids=(2, 8, 13),
        algorithm="dspark",
    )


@pytest.mark.unit
def test_dspark_collator_isolates_documents_without_losing_tail_supervision():
    batch = collate_dspark_samples([_sample("a"), _sample("b", 20)], "cpu", block_size=3)

    assert tuple(batch["input_ids"].shape) == (1, 23)
    assert batch["document_ids"].tolist() == [[0] * 13 + [1] * 10]
    # The three pad rows between the documents are unsupervised; the tail
    # tokens of the first document keep theirs.
    mask = batch["loss_mask"][0].tolist()
    assert mask[10:13] == [0, 0, 0]
    assert mask[6:9] == [1, 1, 1]
    assert batch["position_ids"][0, :10].tolist() == list(range(10))
    assert batch["position_ids"][0, 13:].tolist() == list(range(20, 30))


class _FakeDSpark(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(2.0))

    def forward(self, **batch):
        loss = self.scale.square()
        device = batch["input_ids"].device
        metrics = {
            "loss_sum": torch.tensor(99.0, device=device),
            "loss_total": torch.tensor(1.0, device=device),
            "full_acc_sum": torch.tensor(3.0, device=device),
            "full_acc_total": torch.tensor(5.0, device=device),
            "accept_rate_sum": torch.tensor(4.0, device=device),
            "accept_rate_total": torch.tensor(5.0, device=device),
            "ce_loss_sum": torch.tensor(2.0, device=device),
            "ce_loss_total": torch.tensor(1.0, device=device),
            "tv_loss_sum": torch.tensor(6.0, device=device),
            "tv_loss_total": torch.tensor(2.0, device=device),
            "confidence_loss_sum": torch.tensor(3.0, device=device),
            "confidence_loss_total": torch.tensor(1.0, device=device),
        }
        return None, loss, metrics


@pytest.mark.unit
def test_dspark_loss_adapts_speculators_metrics():
    batch = collate_dspark_samples([_sample("a")], "cpu", block_size=3)

    loss, metrics = compute_dspark_loss(_FakeDSpark(), batch, {})

    assert loss.item() == 4.0
    assert metrics["loss_sum"].item() == 20.0
    assert metrics["token_count"].item() == 5.0
    assert metrics["top1_correct"].item() == 3.0
    assert metrics["accept_rate_sum"].item() == 4.0
    assert metrics["ce_loss_sum"].item() == 2.0
    assert metrics["ce_loss_total"].item() == 1.0
    assert metrics["tv_loss_sum"].item() == 6.0
    assert metrics["tv_loss_total"].item() == 2.0
    assert metrics["confidence_loss_sum"].item() == 3.0
    assert metrics["confidence_loss_total"].item() == 1.0


@pytest.mark.unit
def test_dspark_syncs_restricted_draft_and_verifier_heads():
    model = torch.nn.Module()
    model.lm_head = torch.nn.Linear(2, 3, bias=False)
    model.verifier_lm_head = torch.nn.Linear(2, 3, bias=False)
    target = torch.arange(10, dtype=torch.float32).reshape(5, 2)

    sync_speculator_lm_heads(model, target, torch.tensor([0, 2, 4]))

    expected = target[[0, 2, 4]]
    assert torch.equal(model.lm_head.weight, expected)
    assert torch.equal(model.verifier_lm_head.weight, expected)


@pytest.mark.unit
def test_eagle3_sync_touches_only_the_verifier_head():
    model = torch.nn.Module()
    model.lm_head = torch.nn.Linear(2, 3, bias=False)
    model.verifier_lm_head = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.lm_head.weight.fill_(7.0)
        model.verifier_lm_head.weight.fill_(0.0)
    target = torch.arange(10, dtype=torch.float32).reshape(5, 2)

    sync_speculator_lm_heads(
        model,
        target,
        torch.tensor([1, 3]),
        heads=("verifier_lm_head",),
    )

    assert torch.equal(model.verifier_lm_head.weight, target[[1, 3]])
    assert bool((model.lm_head.weight == 7.0).all())


class _TrainerKwargsModel(torch.nn.Module):
    def __init__(self, loss_config, *, supports_explicit_loss=True):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))
        self.loss_config = loss_config
        self.supports_explicit_loss = supports_explicit_loss
        self.resolved_kwargs = None

    def get_trainer_kwargs(self, **kwargs):
        self.resolved_kwargs = kwargs
        train_kwargs = {
            "loss_config": self.loss_config,
            "max_anchors": kwargs["max_anchors"],
        }
        if self.supports_explicit_loss:
            train_kwargs["tv_loss_fn"] = kwargs["loss_implementation"]
        return train_kwargs, {}


def _trainer_args():
    return type(
        "Args",
        (),
        {
            "draft_dspark_loss_fn": '{"ce": 0.1, "tv": 0.9}',
            "draft_dspark_decay_gamma": 4.0,
            "draft_dspark_max_anchors": 64,
            "draft_dspark_confidence_head_alpha": 1.0,
            "draft_dspark_per_position_loss_weight": "fixed-exp-decay",
            "draft_dspark_dpace_alpha": 0.5,
        },
    )()


@pytest.mark.unit
@pytest.mark.parametrize(("npu", "implementation"), [(True, "eager"), (False, "fused")])
def test_dspark_selects_native_loss_implementation(monkeypatch, npu, implementation):
    model = _TrainerKwargsModel({})
    monkeypatch.setattr(dspark, "get_accelerator", _fake_accel("npu" if npu else "cpu", "hccl" if npu else "gloo"))

    train_kwargs = dspark_trainer_kwargs(model, _trainer_args())

    assert model.resolved_kwargs["loss_implementation"] == implementation
    assert train_kwargs["tv_loss_fn"] == implementation


@pytest.mark.unit
def test_dspark_rejects_legacy_fused_loss_resolver_on_npu(monkeypatch):
    model = _TrainerKwargsModel({}, supports_explicit_loss=False)
    monkeypatch.setattr(dspark, "get_accelerator", _fake_accel("npu", "hccl"))

    with pytest.raises(RuntimeError, match="explicit eager DSpark losses"):
        dspark_trainer_kwargs(model, _trainer_args())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))


# --------------------------------------------------------------------------
# Anchor-mask supervision (review round 7)
#
# ``select_anchors`` already clears the last ``block_size`` of the packed
# tensor before choosing anchors, so VIME only has to guard document seams when
# several documents are packed. These tests pin that behaviour: for a single
# document every supervised position of every chosen block must survive.
# --------------------------------------------------------------------------


def _make_sample(window: int, block_size: int, sample_id: str = "w") -> DraftFeatureSample:
    """An all-ones-mask sample of the requested window length."""

    return DraftFeatureSample(
        input_ids=torch.arange(window, dtype=torch.long),
        loss_mask=torch.ones(window, dtype=torch.float32),
        position_ids=torch.arange(window, dtype=torch.long),
        aux_hidden_states=torch.randn(window, 6),
        final_hidden_states=torch.randn(window, 2),
        rollout_id=1,
        target_weight_version="4",
        original_sample_id=sample_id,
        prompt_length=0,
        response_length=window,
        window_start=0,
        window_end=window,
        aux_layer_ids=(2, 8, 13),
        algorithm="dspark",
    )


@pytest.mark.unit
@pytest.mark.parametrize("window", [9, 16, 64, 128, 512])
def test_dspark_collate_preserves_single_document_supervision(window):
    """A single document keeps every supervised position in its blocks."""

    import torch

    from vime.speculative_training.backends.dspark import collate_dspark_samples

    block_size = 7
    batch = collate_dspark_samples(
        [_make_sample(window, block_size)],
        torch.device("cpu"),
        block_size=block_size,
    )
    mask = batch["loss_mask"][0]
    # The collator shifts the token mask to prediction semantics: position i is
    # supervised iff token x[i+1] is, so an all-ones token mask keeps every
    # position except the last (whose prediction leaves the window).
    supervised = int(mask.sum().item())
    assert supervised == window - 1, f"window={window}: {supervised} != {window - 1}"
    assert float(mask[-1].item()) == 0.0, "the last position has no in-window target"
    assert bool((mask[:-1] > 0).all()), "everything else keeps its supervision"


@pytest.mark.unit
def test_dspark_collate_pads_document_seams_instead_of_clearing_tails():
    """The seam gets unsupervised pad rows so each document keeps its tail."""

    import torch

    from vime.speculative_training.backends.dspark import collate_dspark_samples

    block_size = 7
    doc_a = _make_sample(16, block_size)
    doc_b = _make_sample(16, block_size)
    batch = collate_dspark_samples(
        [doc_a, doc_b],
        torch.device("cpu"),
        block_size=block_size,
    )
    mask = batch["loss_mask"][0]
    # doc A occupies [0, 16), then block_size pad rows, then doc B from 23.
    assert tuple(batch["input_ids"].shape) == (1, 16 + block_size + 16)
    assert int(mask[16 : 16 + block_size].sum().item()) == 0
    # doc A keeps its tail supervision: only the position with no in-window
    # target (index 15) stays clear.
    assert bool((mask[16 - block_size : 15] > 0).all())
    assert float(mask[15].item()) == 0.0
    # doc B is unchanged; the packed tail is masked by the model itself.
    assert bool((mask[16 + block_size : -1] > 0).all())
    assert float(mask[-1].item()) == 0.0


@pytest.mark.unit
def test_select_anchors_excludes_the_packed_tail_by_itself():
    """The library already trims the tail; VIME must not rely on doing it."""

    import pytest as _pytest
    import torch

    select_anchors = _pytest.importorskip("speculators.models.dflash.utils").select_anchors

    window, block_size = 32, 7
    mask = torch.ones(1, window)
    anchors, valid = select_anchors(mask, num_anchors=64, block_size=block_size)
    anchors = anchors[valid]
    assert bool((anchors + block_size <= window).all()), "a selected anchor would run past the window"


# --------------------------------------------------------------------------
# Prediction-semantics alignment (review round 8)
#
# VIME's collector marks "token x[i] is supervised". Speculators' DSpark path
# reads the same tensor for supervision of the prediction at i, which targets
# x[i+1]. The collator shifts once so both uses agree. These tests pin the shift
# and prove it changes the gradient the way the contract requires.
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_dspark_collate_shifts_mask_to_prediction_semantics():
    """Position i is supervised iff token x[i+1] is."""

    import torch

    from vime.speculative_training.backends.dspark import collate_dspark_samples

    # reviewer's table: A is prompt, then B C D E F with D masked out
    token_mask = torch.tensor([0.0, 1.0, 1.0, 0.0, 1.0, 1.0])
    sample = _make_sample(6, 2)
    sample.loss_mask = token_mask

    batch = collate_dspark_samples([sample], torch.device("cpu"), block_size=2)

    # M_pred[i] = M_token[i+1]; the last slot has no in-window target
    assert batch["loss_mask"][0].tolist() == [1.0, 1.0, 0.0, 1.0, 1.0, 0.0]


@pytest.mark.unit
def test_dspark_first_response_token_loses_no_supervision():
    """The first response token's prediction is supervised even though the
    prompt token itself is not."""

    import torch

    from vime.speculative_training.backends.dspark import collate_dspark_samples

    token_mask = torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0])  # 2 prompt, 3 response
    sample = _make_sample(5, 2)
    sample.loss_mask = token_mask

    batch = collate_dspark_samples([sample], torch.device("cpu"), block_size=2)
    mask = batch["loss_mask"][0].tolist()

    # position 1 predicts the first response token (index 2) and must be kept
    assert mask[1] == 1.0, "the first response token keeps a supervised prediction"
    # position 0 predicts prompt token 1, which is not supervised
    assert mask[0] == 0.0


@pytest.mark.unit
def test_dspark_packed_documents_shift_independently():
    """Each document shifts on its own; no value crosses the seam."""

    import torch

    from vime.speculative_training.backends.dspark import collate_dspark_samples

    a = _make_sample(4, 2)
    a.loss_mask = torch.tensor([0.0, 1.0, 1.0, 1.0])
    b = _make_sample(4, 2, sample_id="b")
    b.loss_mask = torch.tensor([0.0, 1.0, 1.0, 1.0])

    batch = collate_dspark_samples([a, b], torch.device("cpu"), block_size=2)
    mask = batch["loss_mask"][0]

    # doc A shifts to [1,1,1,0], then the seam gets two unsupervised pad rows,
    # then doc B shifts to [1,1,1,0] on its own.
    assert tuple(batch["input_ids"].shape) == (1, 10)
    assert batch["document_ids"].tolist() == [[0] * 6 + [1] * 4]
    assert mask[0:4].tolist() == [1.0, 1.0, 1.0, 0.0]
    assert mask[4:6].tolist() == [0.0, 0.0]
    assert mask[6:10].tolist() == [1.0, 1.0, 1.0, 0.0]


@pytest.mark.unit
def test_dspark_mask_shift_changes_the_gradient_as_expected():
    """The shift moves gradient from unsupported to supported positions.

    A tiny stand-in for speculators' aligned_loss_mask + CE: the prediction at
    position i is compared against token x[i+1], and supervision is the mask at
    i. With the unshifted mask the wrong positions get gradient.
    """

    import torch

    token_mask = torch.tensor([0.0, 1.0, 1.0, 0.0, 1.0, 1.0])

    def grad_per_position(mask: torch.Tensor) -> list[float]:
        torch.manual_seed(0)
        logits = torch.randn(6, 8, requires_grad=True)
        targets = torch.randint(0, 8, (6,))
        ce = -torch.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        (ce * mask).sum().backward()
        return logits.grad.abs().sum(dim=-1).tolist()

    shifted = torch.zeros_like(token_mask)
    shifted[:-1] = token_mask[1:]

    unshifted_grad = grad_per_position(token_mask)
    shifted_grad = grad_per_position(shifted)

    # token supervision lives at positions 1,2,4,5 -> prediction positions 0,1,3,4
    supported = {0, 1, 3, 4}
    for i in range(6):
        if i in supported:
            assert shifted_grad[i] > 0, f"position {i} must receive gradient after the shift"
        else:
            assert shifted_grad[i] == 0, f"position {i} must not receive gradient after the shift"
    # and the unshifted version gets it wrong on at least one position
    wrong = [i for i in range(6) if (unshifted_grad[i] > 0) != (i in supported)]
    assert wrong, "the unshifted mask should disagree on at least one position"

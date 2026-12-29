"""The annotation must not depend on the inference batch size.

On a GPU the same window gives slightly different logits in a batch of 35 than in a batch of 12,
because kernels choose tiling and reduction order from the tensor shape. In bfloat16 that is
enough to flip near-tied decoding decisions: on 20 Mb of tomato, batch 35 against 12 changed 0.7%
of CDS structures and a third of the gene and UTR ends, with identical windows. predict.sh picks the
batch size from free VRAM, so two users on different cards got different annotations.

These tests stand in for that kernel behaviour with a model whose output deliberately depends on
the batch shape, then check that a fixed compute shape removes the dependence.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import xarray as xr

from src import prediction_checkpoint as checkpoint
from src.prediction import merge_prediction_datasets
from src.tests.test_prediction_resume import predict


class ShapeSensitive:
    """Logits that drift with the batch shape and with the other rows in the pass.

    Both happen on the real GPU: PlantCAD2 runs packed, so a row's arithmetic depends on
    which rows share its forward pass, not only on how many there are.
    """

    def __init__(self):
        self.shapes = []
        self.config = SimpleNamespace(
            token_class_names=["a", "b"],
            token_entity_names_with_background=lambda: ["background", "gene"],
            use_precomputed_base_encodings=False,
        )

    def __call__(self, input_ids, inputs_embeds=None):
        self.shapes.append(tuple(input_ids.shape))
        values = input_ids.float() + input_ids.sum(dim=1, keepdim=True)
        values = values + 1e-3 * input_ids.shape[0]  # the batch-shape dependence
        values = values + 1e-6 * input_ids.sum()  # the dependence on the other rows
        return torch.stack((values, -values), dim=-1)

    def aggregate_logits(self, logits):
        return logits * 2


def windows(n, width=8, seed=0):
    rng = np.random.default_rng(seed)
    return torch.tensor(rng.integers(0, 5, size=(n, width)))


def forward(ids, outer, compute, first=0):
    """Run ids through _forward_logits as the pipeline does, in outer batches of `outer`.

    Outer batches end on the first group boundary at or after `outer` windows, which is what
    pending_batches guarantees, so a group is never split across two calls.
    """
    model = ShapeSensitive()
    tok, feat, start = [], [], 0
    n = len(ids)
    while start < n:
        stop = start + outer
        if (
            compute
        ):  # extend the cut to the next group boundary, as pending_batches does
            stop = -(-(first + stop) // compute) * compute - first
        stop = min(stop, n)
        gids = list(range(first + start, first + stop))
        t, f = predict._forward_logits(ids[start:stop], gids, None, model, compute)
        tok.append(t)
        feat.append(f)
        start = stop
    return np.concatenate(tok), np.concatenate(feat), model.shapes


def test_reverse_control_shape_sensitive_model_does_depend_on_batch_size():
    """Without a fixed compute shape the stand-in reproduces the bug -- otherwise the tests
    below would pass for the wrong reason."""
    ids = windows(23)
    a, _, _ = forward(ids, outer=7, compute=None)
    b, _, _ = forward(ids, outer=5, compute=None)
    assert not np.array_equal(a, b)


@pytest.mark.parametrize("outer", [1, 2, 3, 5, 7, 11, 23, 40])
def test_fixed_compute_shape_makes_logits_independent_of_batch_size(outer):
    ids = windows(23)
    ref_tok, ref_feat, _ = forward(ids, outer=4, compute=4)
    tok, feat, _ = forward(ids, outer=outer, compute=4)
    assert np.array_equal(tok, ref_tok)
    assert np.array_equal(feat, ref_feat)


@pytest.mark.parametrize("outer", [1, 3, 4, 9, 23])
def test_model_only_ever_sees_the_compute_shape(outer):
    _, _, shapes = forward(windows(23), outer=outer, compute=4)
    assert shapes and set(shapes) == {(4, 8)}


def test_padding_rows_are_dropped_and_rows_line_up():
    """A short final group is filled with copies of its last window; only the real rows come back,
    in order, each as the model computed it inside its own group."""
    ids = windows(5)
    tok, feat, _ = forward(ids, outer=5, compute=4)
    assert tok.shape == (5, 8, 2) and feat.shape == (5, 8, 2)
    model = ShapeSensitive()
    first = model(ids[0:4]).float()
    last = model(torch.cat([ids[4:5], ids[4:5].expand(3, -1)])).float()
    expected = torch.cat([first, last[:1]]).numpy()
    assert np.array_equal(tok, expected)


def test_none_keeps_one_forward_pass_per_batch():
    _, _, shapes = forward(windows(10), outer=10, compute=None)
    assert shapes == [(10, 8)]


def test_rejects_a_nonpositive_compute_batch_size():
    with pytest.raises(ValueError, match="compute_batch_size must be positive"):
        predict._forward_logits(windows(3), [0, 1, 2], None, ShapeSensitive(), 0)


def test_rejects_window_ids_that_do_not_match_the_windows():
    with pytest.raises(ValueError, match="window ids"):
        predict._forward_logits(windows(3), [0, 1], None, ShapeSensitive(), 2)


def test_groups_are_cut_on_global_window_id_not_on_position_in_the_batch():
    """The bug this guards against: grouping inside each outer batch made window 8 share a group
    with 9-15 at batch 35 but sit in a padded group of 8-11 at batch 12, so its output moved."""
    ids = windows(24)
    model = ShapeSensitive()
    predict._forward_logits(ids[:8], list(range(16, 24)), None, model, 8)
    assert model.shapes == [(8, 8)]
    model = ShapeSensitive()
    predict._forward_logits(ids[:5], list(range(11, 16)), None, model, 8)
    # ids 11-15 are the tail of group 1, so they are one short group, padded to 8
    assert model.shapes == [(8, 8)]
    model = ShapeSensitive()
    predict._forward_logits(ids[:9], list(range(8, 17)), None, model, 8)
    # ids 8-15 are a whole group and 16 starts the next one: two calls, never one of nine
    assert model.shapes == [(8, 8), (8, 8)]


@pytest.mark.parametrize("first", [0, 8, 24])
def test_a_rank_or_resume_offset_keeps_groups_aligned(first):
    """Windows a rank owns start at a multiple of the group size, so its groups match a full run."""
    ids = windows(16)
    ref, _, _ = forward(ids, outer=16, compute=8, first=first)
    got, _, _ = forward(ids, outer=3, compute=8, first=first)
    assert np.array_equal(ref, got)


def run(root, batch, compute, monkeypatch, length=61, classifier=None):
    """End to end through _create_predictions, Zarr segments and the merge."""
    monkeypatch.setattr(predict, "process_group", lambda: (0, 1))
    monkeypatch.setattr(predict, "barrier", lambda: None)
    values = (np.arange(length) * 7 + 3) % 5
    ds = xr.Dataset(
        {
            "sequence_input_ids": (
                ["strand", "sequence"],
                np.stack([values, (values + 1) % 5]),
            )
        },
        coords={"strand": ["positive", "negative"], "sequence": np.arange(length)},
    )
    checkpoint.prepare_run(str(root), {"model": "test"}, length)
    predict._create_predictions(
        ds=ds,
        base_model=None,
        classifier=classifier or ShapeSensitive(),
        tokenizer=SimpleNamespace(unk_token_id=0),
        species_id="sp",
        chromosome_id="chr",
        model_checkpoint="test",
        model_path="test",
        output_dir=str(root),
        batch_size=batch,
        window_size=8,
        stride=4,
        device="cpu",
        tqdm_position=0,
        compute_batch_size=compute,
    )
    checkpoint.finish_run(str(root))
    return merge_prediction_datasets(str(root)).load()


def test_end_to_end_predictions_identical_across_batch_sizes(tmp_path, monkeypatch):
    ref = run(tmp_path / "b5", 5, 3, monkeypatch)
    for batch in (1, 2, 4, 9):
        got = run(tmp_path / f"b{batch}", batch, 3, monkeypatch)
        for var in (
            "token_logits",
            "feature_logits",
            "token_predictions",
            "feature_predictions",
        ):
            assert np.array_equal(got[var].values, ref[var].values), (batch, var)


class OOMOnce(ShapeSensitive):
    """Runs out of memory once, on the given forward call, as a busy shared GPU can."""

    def __init__(self, at):
        super().__init__()
        self.at = at
        self.calls = 0

    def __call__(self, input_ids, inputs_embeds=None):
        self.calls += 1
        if self.calls == self.at:
            raise torch.cuda.OutOfMemoryError("simulated CUDA OOM")
        return super().__call__(input_ids, inputs_embeds)


@pytest.mark.parametrize("at", [1, 2, 4, 7])
@pytest.mark.parametrize("batch", [6, 9, 12])
def test_an_oom_retry_does_not_split_a_group(tmp_path, monkeypatch, batch, at):
    """The OOM retry shrinks the batch; it must shrink in whole groups or a group is padded."""
    ref = run(tmp_path / "ref", 5, 3, monkeypatch)
    model = OOMOnce(at)
    got = run(tmp_path / "oom", batch, 3, monkeypatch, classifier=model)
    assert model.calls > at  # the OOM happened and the run carried on
    for var in (
        "token_logits",
        "feature_logits",
        "token_predictions",
        "feature_predictions",
    ):
        assert np.array_equal(got[var].values, ref[var].values), (batch, at, var)
    assert {s[0] for s in model.shapes} == {3}


def test_an_oom_at_one_group_fails_rather_than_change_the_result(tmp_path, monkeypatch):
    """Shrinking below one group would change the arithmetic, so the run must stop instead."""

    class AlwaysOOM(ShapeSensitive):
        def __call__(self, input_ids, inputs_embeds=None):
            raise torch.cuda.OutOfMemoryError("simulated CUDA OOM")

    model = AlwaysOOM()
    with pytest.raises(torch.cuda.OutOfMemoryError):
        run(tmp_path / "x", 9, 3, monkeypatch, classifier=model)


def test_end_to_end_reverse_control(tmp_path, monkeypatch):
    a = run(tmp_path / "a", 5, None, monkeypatch)
    b = run(tmp_path / "b", 2, None, monkeypatch)
    assert not np.array_equal(a["token_logits"].values, b["token_logits"].values)


# ---------------------------------------------------------------------------------------------
# pending_batches must deliver whole groups: aligned cuts, and a rank split on group boundaries
# ---------------------------------------------------------------------------------------------


def batches(total, batch, group, *, rank=0, world=1, done=()):
    records = [
        {"strand": "positive", "window_start": a, "window_stop": b} for a, b in done
    ]
    return [
        ids
        for ids, _ in checkpoint.pending_batches(
            list(range(total)), records, "positive", rank, world, batch, total, group
        )
    ]


@pytest.mark.parametrize("batch", [1, 2, 5, 8, 9, 17, 40])
def test_every_batch_ends_on_a_group_boundary(batch):
    out = batches(40, batch, 8)
    assert [i for ids in out for i in ids] == list(range(40))
    for ids in out[:-1]:
        assert (ids[-1] + 1) % 8 == 0, (batch, ids)


@pytest.mark.parametrize("world", [1, 2, 3, 5])
def test_rank_split_falls_on_group_boundaries_and_covers_everything(world):
    seen = []
    for rank in range(world):
        ids = [i for group in batches(40, 3, 8, rank=rank, world=world) for i in group]
        if ids:
            assert ids[0] % 8 == 0, (world, rank, ids[0])
            seen.extend(ids)
    assert sorted(seen) == list(range(40))


def test_resuming_from_whole_groups_keeps_the_rest_aligned():
    out = batches(40, 3, 8, done=((0, 16),))
    flat = [i for ids in out for i in ids]
    assert flat == list(range(16, 40))
    assert out[0][0] % 8 == 0


def test_group_one_is_the_old_behaviour():
    assert batches(10, 4, 1) == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]


def test_rejects_a_nonpositive_group():
    with pytest.raises(ValueError, match="group size"):
        batches(8, 2, 0)

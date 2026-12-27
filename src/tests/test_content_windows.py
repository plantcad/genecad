"""Content-defined prediction windows.

The property that matters is not that the anchors look reasonable but that the window a base is
decoded from has identical CONTENT at any offset of the same sequence. These tests check that
directly, on the window bytes, rather than trusting the anchor positions.
"""

import numpy as np
import pytest

from src.config import WINDOW_SIZE
from src.sequence import (
    CONTENT_MAX_GAP,
    CONTENT_MIN_GAP,
    content_anchor_candidates,
    content_anchors,
    create_anchor_index_windows,
    create_index_windows,
    create_sequence_windows,
)

BASE_IDS = (3, 4, 5, 6)
UNKNOWN_ID = 2


def tokens(n, seed=0, unknown_runs=()):
    rng = np.random.default_rng(seed)
    seq = rng.choice(np.array(BASE_IDS), size=n)
    for start, length in unknown_runs:
        seq[start : start + length] = UNKNOWN_ID
    return seq


def anchors_of(seq, min_gap=512, max_gap=2048, mask_bits=8):
    cands = content_anchor_candidates(seq, valid_ids=BASE_IDS, mask_bits=mask_bits)
    return content_anchors(cands, len(seq), min_gap=min_gap, max_gap=max_gap)


def window_of_base(seq, anchors, window_size):
    """Map each base to the bytes of the window it is decoded from."""
    bounds = create_anchor_index_windows(anchors, len(seq), window_size)
    out = {}
    for start, stop, v_start, v_stop in bounds:
        chunk = seq[max(0, start) : stop].tobytes()
        for p in range(v_start, v_stop):
            out[p] = chunk
    return out


# --------------------------------------------------------------------------------------------
# The claim: identical DNA is decoded from an identical window whatever offset it sits at
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("shift", [1, 7, 512, 1051, 2048])
def test_window_content_is_identical_under_shift(shift):
    seq = tokens(60_000, seed=1)
    cut = seq[shift:]
    window_size = 4096
    a = window_of_base(seq, anchors_of(seq), window_size)
    b = window_of_base(cut, anchors_of(cut), window_size)
    # Compare the same base of the same DNA, away from both ends.
    disagree = [p for p in range(8192, len(cut) - 8192) if a[p + shift] != b[p]]
    assert not disagree, f"{len(disagree)} bases decoded from a different window"


def test_strided_windows_do_NOT_survive_a_shift():
    """The control: this is the behaviour content-defined windows replace."""
    seq = tokens(60_000, seed=1)
    shift, window_size, stride = 1051, 4096, 2048

    def strided(s):
        pad = (window_size - len(s) % window_size) % window_size
        bounds = create_index_windows(len(s) + pad, window_size, stride)
        out = {}
        for start, stop, v_start, v_stop in bounds:
            chunk = s[start : min(stop, len(s))].tobytes()
            for p in range(v_start, min(v_stop, len(s))):
                out[p] = chunk
        return out

    a, b = strided(seq), strided(seq[shift:])
    disagree = [p for p in range(8192, len(seq) - shift - 8192) if a[p + shift] != b[p]]
    assert disagree, "the strided grid was expected to be offset-dependent"


@pytest.mark.parametrize("seed", range(6))
def test_a_variant_perturbs_only_its_neighbourhood(seed):
    """An edit must not propagate. It may move no anchor at all -- that is the best case -- but it
    must never disturb one far away, which is what makes two haplotypes comparable away from their
    real differences."""
    seq = tokens(60_000, seed=seed)
    at = 30_000
    edited = np.concatenate([seq[:at], np.array(BASE_IDS), seq[at:]])
    a = set(anchors_of(seq).tolist())
    b = {int(x) if x < at else int(x) - 4 for x in anchors_of(edited).tolist()}
    moved = a ^ b
    far = [x for x in moved if abs(x - at) >= 10_000]
    assert not far, f"anchors disturbed far from the edit: {sorted(far)}"
    # Everything upstream of the edit is untouched, which is what locality means here.
    assert {x for x in a if x < at - 32} == {x for x in b if x < at - 32}


def test_unknown_runs_never_host_an_anchor():
    seq = tokens(60_000, seed=3, unknown_runs=[(20_000, 5_000)])
    cands = content_anchor_candidates(seq, valid_ids=BASE_IDS, mask_bits=8)
    inside = [c for c in cands if 20_000 - 16 < c < 25_000]
    assert not inside


def test_unknown_run_does_not_break_invariance():
    seq = tokens(60_000, seed=3, unknown_runs=[(20_000, 5_000)])
    cut = seq[1051:]
    a = window_of_base(seq, anchors_of(seq), 4096)
    b = window_of_base(cut, anchors_of(cut), 4096)
    assert all(a[p + 1051] == b[p] for p in range(8192, len(cut) - 8192))


# --------------------------------------------------------------------------------------------
# The (n, 4) contract, which the batching relies on
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("window_size", [4096, 8192, 10240])
def test_valid_regions_tile_the_sequence_exactly(window_size):
    seq = tokens(50_000, seed=4)
    a = anchors_of(seq, min_gap=window_size // 8, max_gap=window_size // 2)
    w = create_anchor_index_windows(a, len(seq), window_size)
    assert w[0, 2] == 0
    assert w[-1, 3] == len(seq)
    assert np.array_equal(w[1:, 2], w[:-1, 3])
    assert set((w[:, 1] - w[:, 0]).tolist()) == {window_size}
    assert (w[:, 2] >= w[:, 0]).all() and (w[:, 3] <= w[:, 1]).all()
    assert (w[:, 0] >= 0).all()


def test_margin_is_balanced_away_from_the_ends():
    seq = tokens(50_000, seed=5)
    a = anchors_of(seq, min_gap=1024, max_gap=2048)
    w = create_anchor_index_windows(a, len(seq), 4096)
    interior = w[2:-2]
    left = interior[:, 2] - interior[:, 0]
    right = interior[:, 1] - interior[:, 3]
    assert np.abs(left - right).max() <= 1


def test_region_larger_than_the_window_is_refused():
    with pytest.raises(ValueError, match="does not fit"):
        create_anchor_index_windows(np.array([0, 5000]), 20_000, 8192)


@pytest.mark.parametrize(
    "anchors, length",
    [
        (np.array([10, 2000]), 5000),  # does not start at 0
        (np.array([0, 2000, 2000]), 5000),  # not strictly increasing
        (np.array([0, 9000]), 5000),  # past the end
        (np.array([], dtype=np.int64), 5000),
    ],
)
def test_invalid_anchors_are_refused(anchors, length):
    with pytest.raises(ValueError):
        create_anchor_index_windows(anchors, length, 4096)


def test_min_and_max_gap_are_respected():
    seq = tokens(80_000, seed=6)
    a = anchors_of(seq, min_gap=700, max_gap=1500)
    gaps = np.diff(np.append(a, len(seq)))
    assert gaps[:-1].min() >= 700
    assert gaps.max() <= 1500


def test_bad_gap_arguments_are_refused():
    with pytest.raises(ValueError):
        content_anchors(np.array([100]), 1000, min_gap=500, max_gap=100)


# --------------------------------------------------------------------------------------------
# create_sequence_windows with a precomputed index
# --------------------------------------------------------------------------------------------


def test_precomputed_windows_tile_and_round_trip():
    seq = tokens(40_000, seed=7)
    a = anchors_of(seq, min_gap=1024, max_gap=2048)
    bounds = create_anchor_index_windows(a, len(seq), 4096)
    seen = []
    for chunk, local, glob in create_sequence_windows(
        seq, window_size=4096, stride=2048, pad_value=UNKNOWN_ID, windows=bounds
    ):
        assert len(chunk) == 4096
        chunk = np.asarray(chunk)
        assert np.array_equal(chunk[slice(*local)], np.asarray(seq)[slice(*glob)])
        seen.append(glob)
    assert seen[0][0] == 0 and seen[-1][1] == len(seq)
    assert all(b[0] == a_[1] for a_, b in zip(seen, seen[1:]))


def test_default_path_is_untouched():
    seq = tokens(40_000, seed=8)
    kwargs = dict(window_size=4096, stride=2048, pad_value=UNKNOWN_ID)
    a = list(create_sequence_windows(seq, **kwargs))
    b = list(create_sequence_windows(seq, **kwargs, windows=None))
    assert len(a) == len(b)
    for (c1, l1, g1), (c2, l2, g2) in zip(a, b):
        assert np.array_equal(c1, c2) and l1 == l2 and g1 == g2


def test_module_defaults_fit_the_shipped_window():
    """Every default window is a full WINDOW_SIZE of contiguous DNA, so the model still sees one
    8192 bp stretch; only how much of it is kept changes. The margin is thinner than the grid's
    2048 (1024 at the widest gap), which was measured on B73 v5 chr1 to cost -0.05 points of
    exact CDS (95% CI -1.82 to +1.72) and to save 19.5% of GPU time."""
    assert CONTENT_MIN_GAP < CONTENT_MAX_GAP
    assert CONTENT_MAX_GAP < WINDOW_SIZE, "the kept region must leave room for a margin"
    margin_at_widest = (WINDOW_SIZE - CONTENT_MAX_GAP) // 2
    assert margin_at_widest == 1024


# --------------------------------------------------------------------------------------------
# Base token lookup: the vocabularies in this family differ in case and in id layout
# --------------------------------------------------------------------------------------------


class FakeTokenizer:
    def __init__(self, vocab):
        self._vocab = vocab

    def get_vocab(self):
        return dict(self._vocab)


@pytest.mark.parametrize(
    "vocab, expected",
    [
        # PlantCAD2's own base encoder, emarro/pcad2-200M-cnet-baseline
        (
            {
                "[CLS]": 0,
                "[SEP]": 1,
                "[BOS]": 2,
                "[MASK]": 3,
                "[PAD]": 4,
                "[RESERVED]": 5,
                "[UNK]": 6,
                "A": 7,
                "C": 8,
                "G": 9,
                "T": 10,
                "N": 11,
            },
            (7, 8, 9, 10),
        ),
        # a lowercase vocabulary
        (
            {"[PAD]": 0, "[MASK]": 1, "[UNK]": 2, "a": 3, "c": 4, "g": 5, "t": 6},
            (3, 4, 5, 6),
        ),
        # ids out of alphabetical order still come back sorted
        ({"A": 30, "C": 11, "G": 22, "T": 4}, (4, 11, 22, 30)),
    ],
)
def test_base_token_ids(vocab, expected):
    from scripts.predict import base_token_ids

    assert base_token_ids(FakeTokenizer(vocab)) == expected


def test_base_token_ids_refuses_a_vocabulary_without_the_bases():
    from scripts.predict import base_token_ids

    with pytest.raises(ValueError, match="no token for base 'g'"):
        base_token_ids(FakeTokenizer({"A": 1, "C": 2, "T": 3}))


def test_unknown_and_padding_tokens_are_not_anchorable():
    """N and [PAD] must not be eligible, or anchors could land inside an assembly gap."""
    from scripts.predict import base_token_ids

    vocab = {"[PAD]": 4, "[UNK]": 6, "A": 7, "C": 8, "G": 9, "T": 10, "N": 11}
    ids = base_token_ids(FakeTokenizer(vocab))
    assert set(ids).isdisjoint({vocab["N"], vocab["[UNK]"], vocab["[PAD]"]})

import numpy as np
import pandas as pd
import numpy.typing as npt
from numba import njit
from typing import Iterable, Iterator, Literal, cast as cast_type
import logging
import itertools

N_BILUO_TAGS = 4
BILUO_TAGS = "BILU"

logger = logging.getLogger(__name__)

# -------------------------------------------------------------------------------------------------
# Labeling utilities
# -------------------------------------------------------------------------------------------------


def convert_entity_intervals_to_labels(
    intervals: pd.DataFrame,
    domain: tuple[int, int],
    num_labels: int,
    on_overlap: Literal["raise", "warn", "ignore"] = "raise",
) -> npt.NDArray[np.int8]:
    """Convert feature intervals to a 2D label array.

    Parameters
    ----------
    intervals : pd.DataFrame
        DataFrame with columns 'start', 'stop', and 'label' defining the start and stop
        positions for the intervals as well as the 1-based label index for each interval.
        Intervals use inclusive start and exclusive stop boundaries (i.e., [start, stop)).
    domain : tuple[int, int]
        The start and end positions defining the domain to generate labels for;
        domain size D is defined as domain[1] - domain[0]
    num_labels : int
        The number of label classes C, which may be greater than the number of
        unique labels present in `intervals['label']`
    on_overlap : str
        What to do if there are overlapping intervals; one of "raise", "warn", or "ignore"

    Returns
    -------
    np.ndarray
        2D array of shape (D, C) where 1 indicates presence of a label
        and 0 indicates absence.
    """
    # Define domain params
    domain_start, domain_stop = domain
    domain_size = domain_stop - domain_start

    # Handle empty intervals
    if len(intervals) == 0:
        return np.zeros((domain_size, num_labels), dtype=np.int8)

    for col in ["start", "stop", "label"]:
        if col not in intervals.columns:
            raise ValueError(f"Column {col!r} must be present in intervals")

    # Ensure all values are integers
    for col in ["start", "stop", "label"]:
        if not np.issubdtype(
            # pyrefly: ignore[bad-argument-type]
            intervals[col].dtype,
            np.integer,
        ):
            raise ValueError(f"Column '{col}' must contain integers")

    # Check for duplicated rows
    if intervals.duplicated(["start", "stop", "label"]).any():
        raise ValueError("Duplicate intervals found")

    # Check for duplicated bounds
    if on_overlap != "ignore":
        for bound in ["start", "stop"]:
            duplicate_starts = intervals[intervals.duplicated(bound, keep=False)]
            if not duplicate_starts.empty:
                raise ValueError(
                    f"Duplicate {bound} positions found; "
                    "labels should not be generated from overlapping intervals. "
                    f"Examples:\n{duplicate_starts.head()}"
                )

    # Verify labels are in valid range
    invalid_labels = intervals[
        (intervals["label"] < 1) | (intervals["label"] > num_labels)
    ]
    if not invalid_labels.empty:
        raise ValueError(
            f"Labels must be in [1, {num_labels}]. Invalid examples:\n{invalid_labels.head()}"
        )

    # Verify that all intervals are within the domain
    invalid_intervals = intervals[
        (intervals["start"] < domain[0]) | (intervals["stop"] > domain[1])
    ]
    if not invalid_intervals.empty:
        raise ValueError(
            f"Intervals must be within domain {domain}. Invalid examples:\n{invalid_intervals.head()}"
        )

    # Prepare arrays for numba function
    starts = intervals["start"].to_numpy()
    stops = intervals["stop"].to_numpy()
    labels = intervals["label"].to_numpy() - 1  # Convert to 0-indexed

    # Populate labels array
    result = np.zeros((domain_size, num_labels), dtype=np.int32)
    result = _convert_entity_intervals_to_labels(
        starts, stops, labels, domain_start, result
    )

    # Check for any labels that exceed 1
    if on_overlap != "ignore" and (result.sum(axis=1) > 1).any():
        if on_overlap == "raise":
            raise ValueError(
                "Overlapping intervals detected in generated labels. If this is "
                "expected, use `on_overlap='ignore'` to suppress this error."
            )
        elif on_overlap == "warn":
            logger.warning(
                "Overlapping intervals detected in generated labels. If this is "
                "expected, use `on_overlap='ignore'` to suppress this warning."
            )

    # Flatten to binary representation
    result = (result > 0).astype(np.int8)
    return result


@njit
def _convert_entity_intervals_to_labels(starts, stops, labels, domain_start, result):
    for i in range(len(starts)):
        start_idx = starts[i] - domain_start
        stop_idx = stops[i] - domain_start
        label_idx = labels[i]
        result[start_idx:stop_idx, label_idx] += 1
    return result


def _validate_labels(labels: np.ndarray) -> np.ndarray:
    if not isinstance(labels, np.ndarray):
        raise ValueError(f"labels must be a numpy array, got {type(labels)=}")
    if labels.ndim != 1:
        raise ValueError(f"labels must be a 1D array, got {labels.shape=}")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(
            f"labels must be a numpy array of integers, got {labels.dtype=}"
        )
    if np.any(labels < -1):
        raise ValueError(
            f"labels must be in the set {{-1, 0, 1, 2, 3, ...}}, got {set(labels)=}"
        )
    return labels


# -------------------------------------------------------------------------------------------------
# BILUO utilities
# -------------------------------------------------------------------------------------------------


def convert_biluo_index_to_class_name(
    label: int, entity_names: list[str], sentinel_names: tuple[str, str] | None = None
) -> str:
    sentinel_names = _default_sentinels(sentinel_names)
    entity_name = convert_biluo_index_to_entity_name(
        label, entity_names, sentinel_names
    )
    if label < 1:
        return entity_name
    else:
        tag = BILUO_TAGS[(label - 1) % N_BILUO_TAGS]
        return f"{tag}-{entity_name}"


def _default_sentinels(
    sentinel_names: tuple[str, str] | None = None,
) -> tuple[str, str]:
    if sentinel_names is not None:
        if len(sentinel_names) != 2:
            raise ValueError(
                f"sentinel_names must be a tuple of length 2, got {sentinel_names=}"
            )
        return sentinel_names
    return ("mask", "background")


def convert_biluo_entity_names(entity_names: list[str]) -> list[str]:
    """Convert entity names to BILUO-tagged class names.

    Parameters
    ----------
    entity_names : list[str]
        List of entity names to convert

    Returns
    -------
    list[str]
        List of BILUO-tagged class names (B-, I-, L-, U- for each entity)
    """
    return [
        convert_biluo_index_to_class_name(i + 1, entity_names)
        for i in range(len(entity_names) * N_BILUO_TAGS)
    ]


def convert_biluo_index_to_entity_name(
    label: int, entity_names: list[str], sentinel_names: tuple[str, str] | None = None
) -> str:
    sentinel_names = _default_sentinels(sentinel_names)
    if label < -1:
        raise ValueError(f"Label must be in {{-1, 0, 1, 2, ...}}, got {label}")
    if label < 1:
        return sentinel_names[label + 1]
    else:
        entity_idx = (label - 1) // N_BILUO_TAGS
        return entity_names[entity_idx]


def convert_to_biluo_labels(labels: np.ndarray) -> np.ndarray:
    """Convert class labels to BILUO format

    Parameters
    ----------
        labels: 1D array of integer class indices (-1, 0, 1, 2, 3, ...) where
            -1 is a mask class and 0 is a background class

    Returns
    -------
        biluo_indices (np.ndarray): 1D array of integers representing BILUO tags
            where -1 and 0 classes are retained while each other class is expanded
            into 4 separate classes as follows:

        For class C (where C ≥ 1):
        - B-tag (Begin): 1 + (C-1)*4
        - I-tag (Inside): 2 + (C-1)*4
        - L-tag (Last): 3 + (C-1)*4
        - U-tag (Unit): 4 + (C-1)*4

        For example:
        - Class 1 maps to values 1, 2, 3, 4 for B, I, L, U tags
        - Class 2 maps to values 5, 6, 7, 8 for B, I, L, U tags
        - Class 3 maps to values 9, 10, 11, 12 for B, I, L, U tags
    """
    _validate_labels(labels)
    return _convert_to_biluo(labels)


@njit
def _convert_to_biluo(labels):
    n = len(labels)
    biluo_indices = np.zeros(n, dtype=np.int32)

    begin_offset = 1
    inside_offset = 2
    end_offset = 3
    unit_offset = 4
    n_tags = N_BILUO_TAGS

    i = 0
    while i < n:
        # Handle masked positions (-1)
        if labels[i] == -1:
            biluo_indices[i] = -1
            i += 1
            continue

        # Handle outside/background (0)
        if labels[i] == 0:
            biluo_indices[i] = 0
            i += 1
            continue

        # Determine current non-background entity class
        current_class = labels[i]
        start_idx = i

        # Find the end of this entity
        while i < n and labels[i] == current_class:
            i += 1
        offset_class = current_class - 1
        end_idx = i - 1

        # Single token entity (Unit)
        if start_idx == end_idx:
            # Unit span (U-<entity>)
            biluo_indices[start_idx] = unit_offset + offset_class * n_tags
        # Multi-token entity (Begin, Inside, End)
        else:
            # Begin span (B-<entity>)
            biluo_indices[start_idx] = begin_offset + offset_class * n_tags

            # Inside span (I-<entity>)
            for j in range(start_idx + 1, end_idx):
                biluo_indices[j] = inside_offset + offset_class * n_tags

            # End span (L-<entity>)
            biluo_indices[end_idx] = end_offset + offset_class * n_tags

    return biluo_indices


def convert_to_entity_labels(labels: np.ndarray) -> np.ndarray:
    """Convert BILUO class labels to entity labels

    This is the inverse of `convert_to_biluo_labels`.

    Parameters
    ----------
        labels: 1D array of integer class indices from `convert_to_biluo_labels`

    Returns
    -------
        entity_labels: 1D array of integers representing entity labels
    """
    _validate_labels(labels)
    entity_labels = np.where(
        np.isin(labels, [-1, 0]), labels, ((labels - 1) // N_BILUO_TAGS) + 1
    )
    return entity_labels


def convert_entity_labels_to_intervals(
    labels: np.ndarray, class_groups: list[list[int]], mask: np.ndarray | None = None
) -> pd.DataFrame:
    """Create entity intervals from entity labels

    Parameters
    ----------
        labels: 1D array of entity class indices, e.g. as from `convert_to_entity_labels`
        class_groups: A list of length C with each element being a list of input class
            indices to collapse into a single output class. That output class is then
            used to define resulting intervals. All class indices must be positive
            integers, and must include mappings for all possible classes in `labels`
            beyond the background class (0).
        mask: A 1D array of booleans where True indicates a valid position
            and False indicates an invalid position; if an interval contains
            any invalid positions, it is ignored.

    Returns
    -------
        intervals: A dataframe with 3 columns:
            - entity: The entity index
            - start: The start index of the interval (inclusive)
            - stop: The stop index of the interval (inclusive)
    """
    intervals = find_group_intervals(labels, class_groups=class_groups, mask=mask)
    result = []
    for entity in range(len(intervals)):
        starts, stops = intervals[entity]
        entity_intervals = list(zip(starts.tolist(), stops.tolist()))
        for start, stop in entity_intervals:
            result.append(
                {
                    "entity": int(entity + 1),  # Entity indices are 1-based
                    "start": int(start),
                    "stop": int(stop),
                }
            )
    result = pd.DataFrame(
        result,
        # pyrefly: ignore[bad-argument-type]
        columns=["entity", "start", "stop"],
    )
    assert not result.duplicated().any()
    return result


# -------------------------------------------------------------------------------------------------
# Inverval utilities
# -------------------------------------------------------------------------------------------------


def find_intervals(labels: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Find the start and end indices of intervals in a sequence label array

    Parameters
    ----------
        labels: A 1D array of boolean sequence labels in {0, 1} defining
            where intervals exist with shape (N,)
        mask: A 1D array of booleans where True indicates a valid position
            and False indicates an invalid position; if an interval contains
            any invalid positions, it is ignored

    Returns
    -------
        intervals: An array of shape (2, M) containing the start and stop
            indices of the contiguous intervals, i.e. of sequences of 1s in the labels,
            where M is the number of intervals; start and stop indices are 0-based
            and inclusive, i.e. the interval [start, stop] includes both the start
            and stop positions.

    """
    if labels.ndim != 1:
        raise ValueError("Labels must be a 1D array")
    if len((invalid_labels := np.setdiff1d(labels, [0, 1]))) > 0:
        raise ValueError(f"Labels must be 0 or 1, not: {invalid_labels}")

    if mask is not None:
        if mask.shape != labels.shape:
            raise ValueError(
                f"Mask must be the same shape as labels; got {mask.shape=} and {labels.shape=}"
            )
        if not np.issubdtype(mask.dtype, np.bool_):
            raise ValueError(f"Mask must be a boolean array; got {mask.dtype=}")

    diffs = np.diff(np.pad(labels, (1, 1)))
    starts = np.where(diffs == 1)[0]
    stops = np.where(diffs == -1)[0] - 1
    assert starts.ndim == stops.ndim == 1
    assert len(starts) == len(stops)

    if mask is not None and len(starts) > 0:
        valid = np.array([np.all(mask[s : e + 1]) for s, e in zip(starts, stops)])
        starts, stops = starts[valid], stops[valid]

    return np.array([starts, stops])


def find_group_intervals(
    labels: np.ndarray, class_groups: list[list[int]], mask: np.ndarray | None = None
) -> list[np.ndarray]:
    """Find the start and end indices of intervals defined by combinations of classes in a 1D label array

    Parameters
    ----------
        labels: A 1D array of integer sequence labels in {0, 1, 2, 3, ...}
            with shape (N,) and values 0=background, 1=class 1, 2=class 2, etc.
            up to C classes (not including background).
        class_groups: A list of length C with each element being a list of input class
            indices to collapse into a single output class. That output class is then
            used to define resulting intervals. All class indices must be positive
            integers, and must include mappings for all possible classes in `labels`
            beyond the background class (0).
        mask: A 1D array of booleans where True indicates a valid position
            and False indicates an invalid position; if an interval contains
            any invalid positions, it is ignored.

    Returns
    -------
        intervals: A list (of length C) of arrays each with shape (2, M_i) containing the start and
            stop indices of the contiguous intervals for a given output class C_i, and number of
            intervals M_i.  Interval indexes are 0-based and inclusive on both sides.

    Examples
    --------
    >>> labels = np.array([0, 1, 1, 1, 0, 2, 2, 3, 0])
    >>> class_groups = [[1, 2], [3]]
    >>> find_group_intervals(labels, class_groups)
    [
        array([[1, 5], [3, 6]]), # First class has intervals [1, 3] and [5, 6]
        array([[7], [7]]),       # Second class has interval [7, 7]
    ]
    """
    # Validate class_groups
    input_classes = np.unique([c for group in class_groups for c in group])
    if len(input_classes) == 0:
        return []
    if not np.issubdtype(input_classes.dtype, np.integer):
        raise ValueError(
            f"class_groups must contain only integer values, got {input_classes=}"
        )
    if (input_classes <= 0).any():
        raise ValueError(
            f"class_groups must contain only positive integers, got {input_classes=}"
        )

    # Validate labels
    if labels.ndim != 1:
        raise ValueError(f"labels must be a 1D array, got {labels.shape=}")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(
            f"labels must be a numpy array of integers, got {labels.dtype=}"
        )
    if not np.all(np.isin(labels, np.r_[0, input_classes])):
        max_class = int(input_classes.max())
        raise ValueError(
            f"labels must be in the set {{0, 1, 2, ..., {max_class}}}, got {set(labels)=}"
        )

    result = []
    # For each group, create a binary mask and find intervals
    for group in class_groups:
        # Create binary array where 1 indicates positions with any class from this group
        group_mask = np.isin(labels, group).astype(np.int8)
        # Find intervals of contiguous 1s
        group_intervals = find_intervals(group_mask, mask)
        result.append(group_intervals)

    return result


def find_overlapping_intervals(starts: pd.Series, stops: pd.Series) -> pd.Series:
    """Find intervals that overlap with any other interval."""
    if len(starts) <= 1:
        return pd.Series(False, index=starts.index)
    if not starts.is_monotonic_increasing:
        raise ValueError("Interval starts must be sorted")
    has_overlap = _find_overlapping_intervals(starts.values, stops.values)
    return pd.Series(has_overlap, index=starts.index)


@njit
def _find_overlapping_intervals(starts: np.ndarray, stops: np.ndarray) -> np.ndarray:
    """Fast interval overlap detection with numba.

    Takes sorted arrays of start and stop positions and returns a boolean array
    indicating which intervals overlap with any other interval.
    """
    n = len(starts)
    has_overlap = np.zeros(n, dtype=np.bool_)

    # Edge case: 0 or 1 interval can't overlap
    if n <= 1:
        return has_overlap

    # Track the rightmost endpoint seen so far
    for i in range(n - 1):
        current_stop = stops[i]

        # If the next interval starts before the current one ends, we have an overlap
        for j in range(i + 1, n):
            if starts[j] >= current_stop:
                # Once we reach an interval that starts after the current one ends,
                # we can stop checking further intervals (they're sorted by start)
                break
            # Mark both the current interval and the overlapping one
            has_overlap[i] = True
            has_overlap[j] = True

    return has_overlap


# -------------------------------------------------------------------------------------------------
# Evaluation utilities
# -------------------------------------------------------------------------------------------------


def create_entity_evaluation_intervals(
    true_labels: np.ndarray,
    pred_labels: np.ndarray,
    class_groups: list[list[int]],
    mask: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compare predicted sequence labels with true intervals

    Parameters
    ----------
        true_labels: 1D array of entity class indices, e.g. as from `convert_to_entity_labels`
        pred_labels: 1D array of entity class indices, e.g. as from `convert_to_entity_labels`
        class_groups: A list of length C with each element being a list of input class
            indices to collapse into a single output class. That output class is then
            used to define resulting intervals. All class indices must be positive
            integers, and must include mappings for all possible classes in `labels`
            beyond the background class (0).
        mask: A 1D array of booleans where True indicates a valid position
            and False indicates an invalid position

    Returns
    -------
        intervals: DataFrame containing both labeled (true) and predicted intervals with columns:
            - entity: The entity index
            - start: The start index of the interval
            - stop: The stop index of the interval
            - predicted: True if this interval appeared in the predicted intervals, False otherwise
            - labeled: True if this interval is a ground truth (labeled) interval, False otherwise
    """
    true_intervals = convert_entity_labels_to_intervals(true_labels, class_groups, mask)
    pred_intervals = convert_entity_labels_to_intervals(pred_labels, class_groups, mask)
    key = ["entity", "start", "stop"]
    intervals = (
        pd.merge(
            true_intervals[key].astype(int).assign(labeled=True),
            pred_intervals[key].astype(int).assign(predicted=True),
            on=key,
            how="outer",
        )
        .assign(labeled=lambda df: df["labeled"].notna())
        .assign(predicted=lambda df: df["predicted"].notna())
    )
    assert intervals.notnull().all().all()
    assert not intervals[key].duplicated().any()
    return intervals


def get_evaluation_interval_metrics(intervals: pd.DataFrame) -> pd.Series:
    df = intervals
    assert df[["labeled", "predicted"]].notnull().all().all()
    true_intervals = df["labeled"].sum()
    pred_intervals = df["predicted"].sum()
    true_positives = (df["labeled"] & df["predicted"]).sum()
    false_positives = (df["predicted"] & ~df["labeled"]).sum()

    precision = true_positives / pred_intervals if pred_intervals > 0 else 0
    recall = true_positives / true_intervals if true_intervals > 0 else 0
    f1 = (
        2 * (precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0
    )

    return pd.Series(
        {
            "intervals": len(intervals),
            "true_intervals": true_intervals,
            "predicted_intervals": pred_intervals,
            "true_positives": true_positives,
            "false_positives": false_positives,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    )


# -------------------------------------------------------------------------------------------------
# Window utilities
# -------------------------------------------------------------------------------------------------


# -------------------------------------------------------------------------------------------------
# Content-defined prediction windows
# -------------------------------------------------------------------------------------------------
#
# The default window grid starts at coordinate 0, so which window a base falls in -- and therefore
# how it is decoded -- depends on where the sequence starts. Two assemblies of the same genome that
# differ by an offset disagree on roughly 6% of CDS structures for that reason alone, on sequence
# that is byte-identical.
#
# Anchoring the grid to sequence CONTENT removes that dependence. A position is an anchor when a
# hash of the K bases starting there has zero in its low bits; the rule is purely local, so the same
# stretch of DNA gets the same window boundaries at any offset. Only the first window of a sequence
# is undetermined, because the chain has no earlier anchor to start from; from the first shared
# anchor on, two offsets agree exactly.

CONTENT_KMER = 16
CONTENT_HASH_MULTIPLIER = 0x9E3779B97F4A7C15
CONTENT_MASK_BITS = 12
# Gaps of 3072-6144 put the margin at 1024-2560, thinner than the 2048 of the coordinate grid.
# Measured on B73 v5 chr1: exact-CDS 73.92% vs the grid's 73.97%, a difference of -0.05 points
# (95% CI -1.82 to +1.72), while GPU time falls to 0.805x because the windows are spaced further
# apart. Gaps of 2048-4096 keep the margin at or above today's 2048 and so need no accuracy
# argument at all, at 1.161x; both reproduce exactly, so this is purely a cost choice.
CONTENT_MIN_GAP = 3072
CONTENT_MAX_GAP = 6144


def content_anchor_candidates(
    tokens: npt.ArrayLike,
    valid_ids: tuple[int, ...],
    kmer: int = CONTENT_KMER,
    mask_bits: int = CONTENT_MASK_BITS,
    block: int = 1 << 25,
) -> np.ndarray:
    """Positions whose K-mer hashes to zero in its low `mask_bits` bits.

    Only K-mers made entirely of `valid_ids` (the four bases) are eligible, so anchors never land
    inside a run of unknown bases. Computed in blocks to bound peak memory.
    """
    if kmer < 1:
        raise ValueError(f"kmer must be positive, got {kmer=}")
    if not 1 <= mask_bits <= 32:
        raise ValueError(f"mask_bits must be in range [1, 32], got {mask_bits=}")

    tokens = np.asarray(tokens)
    lookup = np.full(int(max(valid_ids)) + 2, 255, np.uint8)
    for i, token_id in enumerate(sorted(valid_ids)):
        lookup[token_id] = i
    codes = np.where(
        tokens < len(lookup), lookup[np.clip(tokens, 0, len(lookup) - 1)], 255
    )

    mask = (np.uint64(1) << np.uint64(mask_bits)) - np.uint64(1)
    unknown = codes == 255
    found = []
    last_start = len(tokens) - kmer + 1
    for start in range(0, max(0, last_start), block):
        stop = min(start + block, last_start)
        width = stop - start
        acc = np.zeros(width, np.uint32)
        any_unknown = np.zeros(width, bool)
        for offset in range(kmer):
            piece = codes[start + offset : start + offset + width]
            acc = (acc << np.uint32(2)) | np.where(
                unknown[start + offset : start + offset + width], 0, piece
            ).astype(np.uint32)
            any_unknown |= unknown[start + offset : start + offset + width]
        hashed = (
            acc.astype(np.uint64) * np.uint64(CONTENT_HASH_MULTIPLIER)
        ) >> np.uint64(24)
        hit = ((hashed & mask) == 0) & ~any_unknown
        found.append(np.nonzero(hit)[0].astype(np.int64) + start)
    return np.concatenate(found) if found else np.zeros(0, np.int64)


def content_anchors(
    candidates: npt.ArrayLike,
    sequence_length: int,
    min_gap: int = CONTENT_MIN_GAP,
    max_gap: int = CONTENT_MAX_GAP,
) -> np.ndarray:
    """Walk the candidates into anchors spaced between `min_gap` and `max_gap`.

    The first anchor is position 0, which is the one boundary that is not content-defined. Where no
    candidate falls within `max_gap` the chain cuts at `max_gap`; that cut is still a fixed distance
    from a content-defined anchor, so it is shift-invariant too.
    """
    if not 1 <= min_gap <= max_gap:
        raise ValueError(f"need 1 <= min_gap <= max_gap, got {min_gap=} and {max_gap=}")
    candidates = np.asarray(candidates)
    anchors = [0]
    while True:
        last = anchors[-1]
        index = int(np.searchsorted(candidates, last + min_gap))
        if index < len(candidates) and candidates[index] <= last + max_gap:
            nxt = int(candidates[index])
        else:
            nxt = last + max_gap
        if nxt >= sequence_length:
            break
        anchors.append(nxt)
    return np.array(anchors, np.int64)


def create_anchor_index_windows(
    anchors: npt.ArrayLike,
    sequence_length: int,
    window_size: int,
) -> np.ndarray:
    """Index windows of `window_size` whose valid regions are the gaps between `anchors`.

    Same (n, 4) contract as `create_index_windows`: [start, stop, v_start, v_stop], with the valid
    regions mutually exclusive and collectively exhaustive over the sequence. Each window is centred
    on its valid region, so the context dropped on each side is (window_size - gap) / 2; windows at
    the sequence ends are shifted inwards instead, as the strided grid already does.
    """
    anchors = np.asarray(anchors, np.int64)
    if anchors.ndim != 1 or len(anchors) == 0:
        raise ValueError("anchors must be a non-empty 1-D array")
    if anchors[0] != 0:
        raise ValueError(f"the first anchor must be 0, got {anchors[0]}")
    if np.any(np.diff(anchors) <= 0):
        raise ValueError("anchors must be strictly increasing")
    if anchors[-1] >= sequence_length:
        raise ValueError(
            f"anchors must lie before {sequence_length=}, got {anchors[-1]}"
        )

    v_starts = anchors
    v_stops = np.append(anchors[1:], sequence_length)
    gaps = v_stops - v_starts
    if np.any(gaps > window_size):
        worst = int(gaps.max())
        raise ValueError(
            f"a valid region of {worst} bp does not fit in {window_size=}; "
            f"lower max_gap to at most window_size - 2 * the margin you want"
        )

    left = (window_size - gaps) // 2
    starts = v_starts - left
    # Shift windows that would fall off either end inwards, keeping every window the same size.
    starts = np.clip(starts, 0, max(0, sequence_length - window_size))
    starts = np.minimum(starts, v_starts)
    starts = np.maximum(starts, v_stops - window_size)
    starts = np.maximum(starts, 0)
    return np.column_stack((starts, starts + window_size, v_starts, v_stops))


def create_sequence_windows(
    sequence: npt.ArrayLike,
    window_size: int,
    stride: int,
    pad_value: int = 0,
    windows: npt.ArrayLike | None = None,
) -> Iterator[tuple[npt.ArrayLike, tuple[int, int], tuple[int, int]]]:
    """Create windows for mutually exclusive, collectively exhaustive operations on a sequence.

    Parameters
    ----------
        sequence: The sequence to create windows for of shape (N, ...)
        window_size: The size of the windows to create
        stride: The stride of the windows
        pad_value: The value to pad the sequence with
        windows: Precomputed (n, 4) index windows, as returned by `create_index_windows` or
            `create_anchor_index_windows`; when given, `stride` is unused

    Returns
    -------
        windows: An iterator of tuples containing:
            - chunk: Sequence chunk of shape (window_size, ...) from first dimension slice of `sequence`;
                this length is guaranteed for all chunks through the use of padding where necessary
            - local_window: The local window boundaries describing what part of `chunk` is valid; e.g.
                all `chunk[slice(*local_window)]` subarrays are mutually exclusive and collectively exhaustive
                across the original sequence
            - global_window: The global window boundaries describing what part of `chunk` is valid
                within the context of the entire sequence; e.g. `sequence[slice(*global_window)]` is
                equivalent to `chunk[slice(*local_window)]`
    """
    sequence = np.asarray(sequence)
    sequence_length = len(sequence)
    bounds = (0, sequence_length)
    pad = (window_size - sequence_length % window_size) % window_size
    # Windows that reach past the end are padded one at a time: padding the whole
    # sequence would copy it.
    if windows is None:
        windows = create_index_windows(sequence_length + pad, window_size, stride)
    else:
        windows = np.asarray(windows)
    global_bounds, local_bounds = windows.T[:2], windows.T[2:]
    local_bounds = np.clip(local_bounds, *bounds)
    for start, stop, v_start, v_stop in zip(*global_bounds, *local_bounds):
        assert stop - start == window_size, (
            f"Window size mismatch: {stop - start} != {window_size}"
        )
        if stop <= sequence_length:
            chunk = sequence[start:stop]
        else:
            chunk = np.full(
                (window_size, *sequence.shape[1:]), pad_value, dtype=sequence.dtype
            )
            chunk[: max(0, sequence_length - start)] = sequence[start:]
        assert len(chunk) == window_size, (
            f"Chunk size mismatch: {len(chunk)} != {window_size}"
        )
        if v_start == v_stop:
            continue
        global_window = (v_start, v_stop)
        local_window = (
            v_start - start,
            v_stop - start,
        )  # define local window relative to global window
        assert local_window[0] >= 0 and local_window[1] <= window_size
        yield chunk, local_window, global_window


def create_index_windows(
    sequence_length: int,
    window_size: int,
    stride: int,
) -> np.ndarray:
    """Create indexes for mutually exclusive, collectively exhaustive operations on a sequence.

    Parameters
    ----------
    sequence_length : int
        Total length of the sequence to process, must be even
    window_size : int
        Size of each window, must be even
    stride : int
        The step size between consecutive windows, must be in range [1, window_size].
        `sequence_length` must be divisible by `stride`.

    Returns
    -------
    np.ndarray
        Array of shape (n, 4) with columns: [starts, stops, v_starts, v_stops]
        where:
        - starts, stops: full window boundaries
        - v_starts, v_stops: valid region boundaries within each window that cumulatively
            define mutually exclusive, collectively exhaustive slices
    """
    if sequence_length % 2 != 0:
        raise ValueError(f"sequence_length must be even, got {sequence_length=}")

    if window_size % 2 != 0:
        raise ValueError(f"window_size must be even, got {window_size=}")

    if not 1 <= stride <= window_size:
        raise ValueError(f"stride must be in range [1, {window_size}], got {stride=}")

    if sequence_length % stride != 0:
        raise ValueError(
            f"sequence_length must be divisible by stride, got {sequence_length} and {stride} (quotient={sequence_length / stride})"
        )

    # Handle edge case with only one valid region
    if window_size >= sequence_length:
        return np.array([[0, sequence_length, 0, sequence_length]])

    # Calculate margin based on stride and window_size
    # Margin is the amount dropped from each side in overlapping windows to define the valid region
    # Examples:
    # - stride = window_size: margin = 0 (no overlap, valid region is full window)
    # - stride = window_size / 2: margin = window_size / 4 (25% dropped from each side)
    # - stride = window_size / 4: margin = window_size * 3/8 (37.5% dropped from each side)
    margin = int((window_size - stride) / 2)

    # Generate starts and stops for windows
    starts = np.arange(0, sequence_length - window_size + 1, stride)
    stops = starts + window_size

    # Create all valid region starts/stops
    v_starts = np.maximum(starts, starts + margin * (starts > 0))
    v_stops = np.minimum(stops, stops - margin * (stops < sequence_length))

    # Validate coverage: check that each valid region connects with the next
    if len(v_starts) > 1:
        gaps = v_starts[1:] - v_stops[:-1]
        if np.any(gaps != 0):
            raise AssertionError(
                f"Valid regions have gaps or overlaps at positions: {np.where(gaps != 0)[0]}"
            )

    # Validate full coverage
    if len(v_starts) > 1 and (v_starts[0] != 0 or v_stops[-1] != sequence_length):
        raise AssertionError(
            f"Valid regions don't span full sequence: starts at {v_starts[0]}, ends at {v_stops[-1]}"
        )

    # Stack into a (n, 4) array
    return np.column_stack((starts, stops, v_starts, v_stops))


def expand_sequence_slice(
    start: int, stop: int, margin: int, sequence_length: int
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Expand a slice on a sequence by a margin.

    This is useful for "expanding" an existing slice on a sequence for operations requiring
    overlapping windows.  The expansion in this case never pads the sequence but instead
    truncates slices at sequence boundaries.

    Parameters
    ----------
    start : int
        Start index of the original slice (inclusive)
    stop : int
        Stop index of the original slice (exclusive)
    margin : int
        Number of positions to expand on each side
    sequence_length : int
        Total length of the sequence (for boundary checking)

    Returns
    -------
    tuple[tuple[int, int], tuple[int, int]]
        First tuple: (window_start, window_stop) - the expanded slice bounds for extracting from the sequence
        Second tuple: (trim_start, trim_stop) - slice bounds within the extracted window to get back original slice

    Examples
    --------
    Extract original slice [10:20] with margin=5 from a sequence of length 100:
    >>> window_slice, trim_slice = expand_sequence_slice(10, 20, 5, 100)
    >>> window_slice  # Extract sequence[5:25] (expanded by 5 on each side)
    (5, 25)
    >>> trim_slice    # Then take expanded_data[5:15] to get back original [10:20]
    (5, 15)

    When expansion hits left boundary (start=2, margin=5):
    >>> window_slice, trim_slice = expand_sequence_slice(2, 8, 5, 100)
    >>> window_slice  # Extract sequence[0:13] (can't expand past start)
    (0, 13)
    >>> trim_slice    # Then take expanded_data[2:8] to get back original [2:8]
    (2, 8)

    Usage pattern:
    >>> start, stop, margin = 10, 20, 5
    >>> window_slice, trim_slice = expand_sequence_slice(start, stop, margin, len(sequence))
    >>> expanded_data = sequence[slice(*window_slice)]  # Get padded window
    >>> original_data = expanded_data[slice(*trim_slice)]  # Trim back to original size
    >>> # original_data is equivalent to sequence[start:stop]
    """
    # Expand the slice by margin, respecting sequence boundaries
    padded_start = max(0, start - margin)
    padded_stop = min(sequence_length, stop + margin)

    # Calculate where to trim within the expanded slice to get back to original window
    trim_start = start - padded_start
    trim_stop = trim_start + (stop - start)

    return (padded_start, padded_stop), (trim_start, trim_stop)


# -------------------------------------------------------------------------------------------------
# Partitioning utilities
# -------------------------------------------------------------------------------------------------


def partition_sequence(
    separators: np.ndarray,
    min_partition_length: int,
    min_separator_length: int,
) -> list[slice]:
    """Partition a sequence based on separator regions.

    Parameters
    ----------
    separators : np.ndarray
        1D array containing only 0 or 1 values, where 1 indicates a position
        that can be used to break the sequence apart (e.g. intergenic regions).
    min_partition_length : int
        Minimum length that a resulting partition can be.
    min_separator_length : int
        Minimum length of consecutive separators required to create a partition boundary.

    Returns
    -------
    list[slice]
        List of slice objects defining the partitions of the original sequence.

    Examples
    --------
    >>> separators = np.array([0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0])
    >>> partition_sequence(separators, min_partition_length=4, min_separator_length=2)
    [slice(0, 4, None), slice(4, 12, None)]
    """
    # Validate inputs
    if separators.ndim != 1:
        raise ValueError(f"separators must be 1D array, got shape {separators.shape}")

    if not np.isin(separators, [0, 1]).all():
        raise ValueError("separators must contain only 0 or 1 values")

    if min_partition_length <= 0:
        raise ValueError(
            f"min_partition_length must be positive, got {min_partition_length}"
        )

    if min_separator_length <= 0:
        raise ValueError(
            f"min_separator_length must be positive, got {min_separator_length}"
        )

    sequence_length = len(separators)

    # Find separator intervals and filter by minimum length
    intervals = find_intervals(separators)
    if intervals.size == 0:
        return [slice(0, sequence_length)]

    starts, ends = intervals
    valid_separators = (ends - starts + 1) >= min_separator_length

    if not valid_separators.any():
        return [slice(0, sequence_length)]

    # Get center points of valid separators as break points
    valid_starts = starts[valid_separators]
    valid_ends = ends[valid_separators]
    break_points = (valid_starts + valid_ends + 1) // 2

    # Create boundaries and ensure minimum partition lengths
    boundaries = np.concatenate([[0], break_points, [sequence_length]])
    boundaries = np.sort(np.unique(boundaries))

    # Generate partitions using numba-accelerated function
    partition_bounds = _merge_small_partitions(boundaries, min_partition_length)

    # Convert to slices and validate
    partitions = [slice(start, end) for start, end in partition_bounds]

    # Ensure partitions are mutually exclusive and collectively exhaustive
    if partitions:
        assert partitions[0].start == 0, (
            f"First partition must start at 0, got {partitions[0].start}"
        )
        assert partitions[-1].stop == sequence_length, (
            f"Last partition must end at {sequence_length}, got {partitions[-1].stop}"
        )

        for i in range(1, len(partitions)):
            assert partitions[i - 1].stop == partitions[i].start, (
                f"Partitions must be contiguous: partition {i - 1} ends at {partitions[i - 1].stop}, "
                f"partition {i} starts at {partitions[i].start}"
            )

    return partitions


@njit
def _merge_small_partitions(
    boundaries: np.ndarray, min_partition_length: int
) -> np.ndarray:
    """Merge partitions that are too small using numba acceleration."""
    partitions = []
    start = 0

    for i in range(1, len(boundaries)):
        end = boundaries[i]
        # Create partition if it's the last one or meets minimum length
        if i == len(boundaries) - 1 or end - start >= min_partition_length:
            partitions.append((start, end))
            start = end

    # Convert to numpy array
    if len(partitions) == 0:
        return np.empty((0, 2), dtype=np.int64)

    result = np.empty((len(partitions), 2), dtype=np.int64)
    for i, (start, end) in enumerate(partitions):
        result[i, 0] = start
        result[i, 1] = end

    return result


# -------------------------------------------------------------------------------------------------
# Decoding utilities
# -------------------------------------------------------------------------------------------------


def transition_matrix_stationary_distribution(
    transition_matrix: np.ndarray,
) -> np.ndarray:
    """Compute the stationary distribution of a markov chain transition matrix.

    Parameters
    ----------
    transition_matrix : np.ndarray of shape (N, N)
        Transition matrix of a markov chain

    Returns
    -------
    np.ndarray of shape (N,)
        Stationary distribution of the markov chain
    """
    eigenvals, eigenvecs = np.linalg.eig(transition_matrix.T)
    # Find closest eigenvalue to 1
    idx = np.argmin(np.abs(eigenvals - 1.0))
    # Extract the corresponding eigenvector and normalize
    dist = np.real(eigenvecs[:, idx])
    dist = dist / dist.sum()
    return dist


def _validate_model_inputs(
    transition_matrix: npt.ArrayLike,
    initial_probs: npt.ArrayLike | None,
    N: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate the transition matrix and initial probabilities of an N-state model.

    Parameters
    ----------
    transition_matrix : npt.ArrayLike
        Matrix of shape (N, N) where element (i, j) represents P(state j | state i).
    initial_probs : npt.ArrayLike | None
        Vector of length N representing initial state probabilities.
    N : int
        Number of states.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Validated and potentially modified (transition_matrix, initial_probs)
    """
    transition_matrix = np.asarray(transition_matrix, dtype=float)

    # Validate inputs
    if transition_matrix.shape != (N, N):
        raise ValueError(
            f"Transition matrix shape {transition_matrix.shape} doesn't match emission probabilities states {N}"
        )

    row_sums = transition_matrix.sum(axis=1)
    if not np.allclose(row_sums, 1.0):
        # Allow tiny floating point drift; if rows are close to 1, normalize with a warning.
        if (
            np.all(np.isfinite(row_sums))
            and np.all(row_sums > 0)
            and np.allclose(row_sums, 1.0, atol=1e-6)
        ):
            logger.warning(
                "Transition matrix rows do not exactly sum to 1; normalizing rows"
            )
            transition_matrix = transition_matrix / row_sums[:, None]
        else:
            raise ValueError("Transition matrix rows must sum to 1")

    if initial_probs is None:
        initial_probs = transition_matrix_stationary_distribution(transition_matrix)
    else:
        initial_probs = np.asarray(initial_probs, dtype=float)
        if initial_probs.shape != (N,):
            raise ValueError(
                f"Initial probabilities shape {initial_probs.shape} doesn't match number of states {N}"
            )
    if not np.isclose(initial_probs.sum(), 1.0):
        raise ValueError(f"Initial probabilities must sum to 1; {initial_probs=}")

    return transition_matrix, initial_probs


def _validate_decode_inputs(
    emission_probs: npt.ArrayLike,
    transition_matrix: npt.ArrayLike,
    initial_probs: npt.ArrayLike | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate inputs for decoding algorithms and compute initial probabilities if needed.

    Parameters
    ----------
    emission_probs : npt.ArrayLike
        Matrix of shape (T, N) where T is sequence length and N is number of states.
    transition_matrix : npt.ArrayLike
        Matrix of shape (N, N) where element (i, j) represents P(state j | state i).
    initial_probs : npt.ArrayLike | None
        Vector of length N representing initial state probabilities.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Validated and potentially modified (emission_probs, transition_matrix, initial_probs)
    """
    # Ensure arrays are float type
    emission_probs = np.asarray(emission_probs, dtype=float)

    _, N = emission_probs.shape
    transition_matrix, initial_probs = _validate_model_inputs(
        transition_matrix, initial_probs, N
    )
    return emission_probs, transition_matrix, initial_probs


@njit
def _viterbi_advance(
    log_emission: np.ndarray,
    log_transition: np.ndarray,
    scores: np.ndarray,
    backpointer: np.ndarray,
    first: int,
) -> None:
    """Numba-accelerated Viterbi recursion over one block of positions.

    Parameters
    ----------
    log_emission : np.ndarray
        Log emission probabilities of shape (T, N) for the block
    log_transition : np.ndarray
        Log transition probabilities of shape (N, N)
    scores : np.ndarray
        Vector of length N holding the best log probability of a path ending in each
        state at the position before the block; overwritten with the values at the
        last position of the block
    backpointer : np.ndarray
        Integer array of shape (T, N) that receives the most likely previous state
    first : int
        Index of the first row of the block to advance over
    """
    T, N = log_emission.shape
    current = np.empty(N)
    for t in range(first, T):
        for j in range(N):
            # Calculate probabilities for each possible previous state
            probs = scores + log_transition[:, j]
            # Find most likely previous state
            backpointer[t, j] = np.argmax(probs)
            # Store probability of most likely path to this state
            current[j] = probs[backpointer[t, j]] + log_emission[t, j]
        scores[:] = current


@njit
def _viterbi_backtrack(backpointer: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Numba-accelerated backtracking through the Viterbi backpointers.

    Parameters
    ----------
    backpointer : np.ndarray
        Integer array of shape (T, N) with the most likely previous state
    scores : np.ndarray
        Vector of length N with the log probability of the best path ending in
        each state at the last position

    Returns
    -------
    np.ndarray
        Vector of length T with most likely state indices at each position
    """
    T = backpointer.shape[0]
    path = np.zeros(T, dtype=np.int64)
    path[T - 1] = np.argmax(scores)

    for t in range(T - 2, -1, -1):
        path[t] = backpointer[t + 1, path[t + 1]]

    return path


@njit
def _replace_interval_classes(
    labels: np.ndarray,
    start_class: int,
    end_class: int,
    middle_class: int,
    target_class: int,
    destination_class: int,
    max_length: int,
) -> np.ndarray:
    result = labels.copy()
    i = 0
    while i < len(labels):
        # Look for start of interval (e.g. 5' UTR for transcript)
        if labels[i] == start_class:
            start_pos = i
            # Look for end of interval (e.g. 3' UTR for transcript)
            j = start_pos + 1
            while j < len(labels) and (
                (j - start_pos <= max_length) or (max_length < 0)
            ):
                if labels[j] == end_class:
                    # Check if middle_class appears at least once in the interval
                    middle_class_found = False
                    for k in range(start_pos + 1, j):
                        if labels[k] == middle_class:
                            middle_class_found = True
                            break

                    if middle_class_found:
                        # Found eligible interval with middle class present;
                        # replace target class with destination class
                        k = start_pos
                        while k <= j:
                            if labels[k] == target_class:
                                result[k] = destination_class
                            k += 1
                    i = j  # Skip to end of this interval
                    break
                j += 1
        i += 1
    return result


def replace_interval_classes(
    labels: np.ndarray,
    start_class: int,
    end_class: int,
    middle_class: int,
    target_class: int,
    destination_class: int,
    max_length: int | None = None,
) -> np.ndarray:
    """Replace target class with destination class within intervals defined by start and end classes.

    As an example, this function can be used to replace intergenic token labels
    between 5' UTRs and 3' UTRs with intron labels.

    Parameters
    ----------
    labels : np.ndarray
        Array of labels to replace
    start_class : int
        Class that marks the start of an interval
    end_class : int
        Class that marks the end of an interval
    middle_class : int
        Class that must appear at least once between start_class and end_class
        for replacement to occur
    target_class : int
        Class to replace within eligible intervals
    destination_class : int
        Class to replace target_class with
    max_length : int | None, optional
        Maximum length of an interval to consider, by default None

    Returns
    -------
    np.ndarray
        Array of labels with target class replaced with destination class within intervals
        defined by start and end classes that contain at least one middle_class
    """
    if max_length is None:
        max_length = -1
    return _replace_interval_classes(
        labels,
        start_class,
        end_class,
        middle_class,
        target_class,
        destination_class,
        max_length,
    )


def regularize_transition_matrix(
    transition_matrix: npt.ArrayLike, alpha: float
) -> npt.ArrayLike:
    """Regularize transition matrix to increase the likelihood of all transitions.

    Parameters
    ----------
    transition_matrix : npt.ArrayLike
        Transition matrix to regularize
    alpha : float, optional
        Amount to add to all transitions

    Returns
    -------
    npt.ArrayLike
        Regularized transition matrix of same shape
    """
    # Add alpha to all transitions and then renormalize rows
    if alpha < 0 or alpha > 1:
        raise ValueError(f"Alpha must be between 0 and 1; got {alpha}")
    if transition_matrix.ndim != 2:
        raise ValueError(
            f"Transition matrix must be a 2D array; got shape {transition_matrix.shape}"
        )
    transition_matrix = (
        # pyrefly: ignore[unsupported-operation]
        transition_matrix + alpha
    )
    transition_matrix = transition_matrix / transition_matrix.sum(axis=1, keepdims=True)
    assert np.allclose(transition_matrix.sum(axis=1), 1)
    return transition_matrix


def viterbi_decode(
    emission_probs: npt.ArrayLike,
    transition_matrix: npt.ArrayLike,
    initial_probs: npt.ArrayLike | None = None,
    alpha: float | None = None,
    epsilon: float | None = None,
) -> npt.NDArray[np.int64]:
    """Find most likely sequence of states using the Viterbi algorithm.

    Parameters
    ----------
    emission_probs : npt.ArrayLike
        Matrix of shape (T, N) where T is sequence length and N is number of states.
        Each element (t, n) represents P(observation at t | state n).
    transition_matrix : npt.ArrayLike
        Matrix of shape (N, N) where element (i, j) represents P(state j | state i).
        Rows must sum to 1.
    initial_probs : npt.ArrayLike, optional
        Vector of length N representing initial state probabilities.
        If None, the stationary distribution of the transition matrix is used.
    alpha : float, optional
        Increase the likelihood of all transitions by this amount; must be between 0 and 1
    epsilon : float, optional
        Minimum probability for any state used to stabilize log probabilities;
        must be between 0 and 1 and defaults to np.finfo(float).eps if not provided

    Returns
    -------
    npt.NDArray[np.int64]
        Vector of length T with most likely state indices at each position
    """
    emission_probs = np.asarray(emission_probs, dtype=float)
    if emission_probs.ndim != 2:
        raise ValueError(
            f"Emission probabilities must be a 2D array; got shape {emission_probs.shape}"
        )
    return viterbi_decode_blocks(
        [emission_probs],
        len(emission_probs),
        transition_matrix,
        initial_probs=initial_probs,
        alpha=alpha,
        epsilon=epsilon,
    )


def viterbi_decode_blocks(
    emission_blocks: Iterable[npt.ArrayLike],
    length: int,
    transition_matrix: npt.ArrayLike,
    initial_probs: npt.ArrayLike | None = None,
    alpha: float | None = None,
    epsilon: float | None = None,
) -> npt.NDArray[np.int64]:
    """Find most likely sequence of states for emissions supplied in consecutive blocks.

    The path is the same as `viterbi_decode` returns for the concatenated blocks, so a
    long sequence can be decoded without holding all of its emissions in memory. Only one
    block is in memory at a time, plus one backpointer per position and state (a single
    byte each for up to 256 states) and the returned path.

    Parameters
    ----------
    emission_blocks : Iterable[npt.ArrayLike]
        Matrices of shape (T_i, N) with the emission probabilities of consecutive
        stretches of the sequence, in order. Each element (t, n) represents
        P(observation at t | state n).
    length : int
        Total number of positions, the sum of T_i over all blocks.
    transition_matrix : npt.ArrayLike
        Matrix of shape (N, N) where element (i, j) represents P(state j | state i).
        Rows must sum to 1.
    initial_probs : npt.ArrayLike, optional
        Vector of length N representing initial state probabilities.
        If None, the stationary distribution of the transition matrix is used.
    alpha : float, optional
        Increase the likelihood of all transitions by this amount; must be between 0 and 1
    epsilon : float, optional
        Minimum probability for any state used to stabilize log probabilities;
        must be between 0 and 1 and defaults to np.finfo(float).eps if not provided

    Returns
    -------
    npt.NDArray[np.int64]
        Vector of length T with most likely state indices at each position
    """
    if alpha is not None:
        transition_matrix = regularize_transition_matrix(transition_matrix, alpha)
    if epsilon is None:
        epsilon = cast_type(float, np.finfo(float).eps)
    if not 0 <= epsilon <= 1:
        raise ValueError(f"Epsilon must be between 0 and 1; got {epsilon}")
    if length < 1:
        raise ValueError("Cannot decode an empty sequence")

    N = np.shape(transition_matrix)[0]
    transition_matrix, initial_probs = _validate_model_inputs(
        transition_matrix, initial_probs, N
    )

    # Work in log space to avoid numerical underflow
    log_transition = np.log(transition_matrix + epsilon)
    log_initial = np.log(initial_probs + epsilon)

    backpointer = np.zeros((length, N), dtype=np.min_scalar_type(N - 1))
    scores = np.zeros(N)
    position = 0
    for block in emission_blocks:
        emission_probs = np.asarray(block, dtype=float)
        if emission_probs.ndim != 2 or emission_probs.shape[1] != N:
            raise ValueError(
                f"Emission block shape {emission_probs.shape} doesn't match {N} states"
            )
        rows = len(emission_probs)
        if position + rows > length:
            raise ValueError(f"Emission blocks exceed the declared length {length}")
        if rows == 0:
            continue

        log_emission = np.ascontiguousarray(np.log(emission_probs + epsilon))
        first = 0
        if position == 0:
            scores[:] = log_initial + log_emission[0]
            first = 1
        _viterbi_advance(
            log_emission,
            log_transition,
            scores,
            backpointer[position : position + rows],
            first,
        )
        position += rows

    if position != length:
        raise ValueError(
            f"Emission blocks cover {position} positions but the length is {length}"
        )
    return _viterbi_backtrack(backpointer, scores)


def brute_force_decode(
    emission_probs: npt.ArrayLike,
    transition_matrix: npt.ArrayLike,
    initial_probs: npt.ArrayLike | None = None,
) -> npt.NDArray[np.int64]:
    """Find most likely sequence of states using brute force computation.

    This function examines all possible state sequences to find the most likely path.
    Only suitable for small examples and unit testing due to exponential complexity.

    Parameters
    ----------
    emission_probs : npt.ArrayLike
        Matrix of shape (T, N) where T is sequence length and N is number of states.
        Each element (t, n) represents P(observation at t | state n).
    transition_matrix : npt.ArrayLike
        Matrix of shape (N, N) where element (i, j) represents P(state j | state i).
        Rows must sum to 1.
    initial_probs : npt.ArrayLike, optional
        Vector of length N representing initial state probabilities.
        If None, the stationary distribution of the transition matrix is used.

    Returns
    -------
    npt.NDArray[np.int64]
        Vector of length T with most likely state indices at each position
    """
    # Validate and prepare inputs
    emission_probs, transition_matrix, initial_probs = _validate_decode_inputs(
        emission_probs, transition_matrix, initial_probs
    )

    T, N = emission_probs.shape

    # Calculate probability of each possible path with brute force
    paths = list(itertools.product(range(N), repeat=T))

    path_probs = []
    for path in paths:
        path_array = np.array(path)

        # Calculate probability of this path
        prob = initial_probs[path_array[0]] * emission_probs[0, path_array[0]]

        for t in range(1, T):
            prob *= (
                transition_matrix[path_array[t - 1], path_array[t]]
                * emission_probs[t, path_array[t]]
            )

        path_probs.append((path_array, prob))

    # Find the path with highest probability
    best_path, _ = max(path_probs, key=lambda x: x[1])

    return np.array(best_path, dtype=np.int64)

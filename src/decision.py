"""PASS/FAIL decision rule (identical for ground truth and predictions).

PASS iff, for every target class 1-5, the observed count equals the requested
expected count AND no non_catalogue part is present.
"""

from __future__ import annotations

from .catalog import TARGET_IDS

PASS = "PASS"
FAIL = "FAIL"


def decide_label(
    observed: dict[int, int],
    expected: dict[int, int],
    non_catalogue_count: int | None,
) -> str | None:
    """Return PASS/FAIL, or None when the decision cannot be made.

    A non-catalogue detection always forces FAIL, even when all five target
    counts match.
    """
    if non_catalogue_count is None:
        return None
    if non_catalogue_count > 0:
        return FAIL
    for cid in TARGET_IDS:
        if int(observed.get(cid, 0)) != int(expected.get(cid, 0)):
            return FAIL
    return PASS


def count_differences(observed: dict[int, int], expected: dict[int, int]) -> dict[int, int]:
    """observed - expected for each target class."""
    return {cid: int(observed.get(cid, 0)) - int(expected.get(cid, 0)) for cid in TARGET_IDS}

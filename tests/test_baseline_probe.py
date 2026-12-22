"""Weight-gated: PROBE scores and logits are bit-identical to the recorded baseline.

Record first, on the code before a post-processing change:
    OMP_NUM_THREADS=4 python scripts/record_probe_baseline.py
"""
import json
import os

import pytest

import record_probe_baseline as rb

pytestmark = pytest.mark.weights


def test_probe_scores_bit_identical_to_baseline(weights_ready, record):
    out = rb.DEFAULT_OUT
    if not out.exists():
        pytest.skip(f"no baseline recorded in {out}")
    baseline = json.loads(out.read_text())
    if baseline["omp_num_threads"] != os.environ.get("OMP_NUM_THREADS", ""):
        pytest.skip(f"run with OMP_NUM_THREADS={baseline['omp_num_threads'] or 'unset'}, as recorded")
    from forensics.probe import ProbeDetector

    detector = ProbeDetector(device=baseline["device"], dtype=baseline["dtype"])
    assert detector.available, detector.unavailable_reason
    problems = rb.compare(detector, rb.DEFAULT_IMAGES, out)
    record("probe_bit_identical_to_baseline", {
        "n_images": len(baseline["images"]), "baseline_commit": baseline["commit"],
        "device": baseline["device"], "dtype": baseline["dtype"], "mismatches": problems})
    assert problems == {}

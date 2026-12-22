"""Weight-gated: DinoLizer probability maps are bit-identical to the recorded baseline.

Record first, on the code before a post-processing change:
    OMP_NUM_THREADS=4 python scripts/record_dinolizer_baseline.py
"""
import os

import pytest

import record_dinolizer_baseline as rb
from forensics import upstream

pytestmark = pytest.mark.weights


def test_probability_maps_bit_identical_to_baseline(weights_ready, record):
    import json

    out = rb.DEFAULT_OUT
    if not (out / "manifest.json").exists():
        pytest.skip(f"no baseline recorded in {out}")
    manifest = json.loads((out / "manifest.json").read_text())
    if manifest["omp_num_threads"] != os.environ.get("OMP_NUM_THREADS", ""):
        pytest.skip(f"run with OMP_NUM_THREADS={manifest['omp_num_threads'] or 'unset'}, as recorded")
    from forensics.dinolizer import DinolizerDetector

    detector = DinolizerDetector(device=manifest["device"], dtype=manifest["dtype"])
    assert detector.available, detector.unavailable_reason
    paths = rb.image_paths(upstream.checkout_dir(upstream.DINOLIZER) / "image_examples")
    problems = rb.compare(detector, paths, out)
    record("dinolizer_bit_identical_to_baseline", {
        "n_images": len(manifest["images"]), "baseline_commit": manifest["commit"],
        "device": manifest["device"], "dtype": manifest["dtype"], "mismatches": problems})
    assert problems == {}

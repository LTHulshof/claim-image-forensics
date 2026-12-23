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


def test_regular_tile_logits_unchanged_by_the_edge_tiles(weights_ready, record):
    """The combined regular + edge pass gives bit-identical regular logits to a regular-only pass."""
    import torch

    from forensics import images, probe

    paths = [p for p in rb.image_paths(rb.DEFAULT_IMAGES)][:4]
    if not paths:
        pytest.skip(f"no images in {rb.DEFAULT_IMAGES}")
    detector = probe.ProbeDetector(device="cpu", dtype="fp32")
    assert detector.available, detector.unavailable_reason
    checked = {}
    for path in paths:
        image = images.load_image(path.read_bytes())
        result = detector.predict(image)
        with torch.no_grad():
            regular_only = detector.patch_logits(probe.preprocess(image))
        assert result.tile_logits == [float(v) for v in regular_only], path.name
        checked[path.name] = {"regular": result.n_patches, "edge": len(result.edge_logits)}
    record("probe_regular_logits_unchanged_by_edge_tiles", checked)

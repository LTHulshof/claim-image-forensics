import math

import numpy as np
import pandas as pd
import pytest

from evaluation import benchmark_metrics as m

Y = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
S = np.array([0.9, 0.8, 0.7, 0.4, 0.2, 0.6, 0.3, 0.2, 0.1, 0.05])


def _frame(y=Y, s=S, errors=None, generators=None):
    n = len(y)
    return pd.DataFrame({"model": "probe", "benchmark": "core", "label": y, "score": s,
                         "error": errors or [""] * n, "generator": generators or ["g"] * n,
                         "time_s": np.arange(1, n + 1, dtype=float), "peak_mem_mb": 100.0})


def test_threshold_metrics_match_hand_computed_values():
    c = m.confusion(Y, (S > 0.5).astype(int))
    assert c == {"tp": 3, "fp": 1, "tn": 4, "fn": 2}
    r = m.threshold_metrics(c)
    assert r["accuracy"] == pytest.approx(0.7)
    assert r["precision"] == pytest.approx(0.75)
    assert r["recall"] == pytest.approx(0.6)
    assert r["f1"] == pytest.approx(2 * 0.75 * 0.6 / 1.35)
    assert r["specificity"] == pytest.approx(0.8) and r["fpr"] == pytest.approx(0.2)
    assert r["fnr"] == pytest.approx(0.4) and r["balanced_accuracy"] == pytest.approx(0.7)
    assert r["mcc"] == pytest.approx(10 / math.sqrt(600))


def test_score_metrics_match_hand_computed_values():
    r = m.score_metrics(Y, S)
    assert r["roc_auc"] == pytest.approx(21.5 / 25)                      # pairs ranked right, tie counts 1/2
    assert r["average_precision"] == pytest.approx(0.2 * 3 + 0.2 * 0.8 + 0.2 * 0.625)
    assert r["recall_at_fpr_1pct"] == pytest.approx(0.6) and r["recall_at_fpr_5pct"] == pytest.approx(0.6)
    assert r["brier"] == pytest.approx((1.14 + 0.5025) / 10)
    assert r["mean_score_ai"] == pytest.approx(0.6) and r["mean_score_real"] == pytest.approx(0.25)
    assert r["best_f1_threshold"] == pytest.approx(0.4) and r["best_f1"] == pytest.approx(0.8)


def test_single_class_slice_gives_none_not_zero():
    y = np.ones(4, dtype=int)
    s = np.array([0.9, 0.2, 0.7, 0.6])
    r = {**m.threshold_metrics(m.confusion(y, (s > 0.5).astype(int))), **m.score_metrics(y, s)}
    assert r["roc_auc"] is None and r["specificity"] is None and r["fpr"] is None
    assert r["balanced_accuracy"] is None and r["mcc"] is None
    assert r["recall_at_fpr_5pct"] is None and r["mean_score_real"] is None
    assert r["recall"] == pytest.approx(0.75) and r["average_precision"] == pytest.approx(1.0)


def test_no_predicted_positives_gives_no_precision_or_f1():
    r = m.threshold_metrics(m.confusion(Y, np.zeros(10, dtype=int)))
    assert r["precision"] is None and r["f1"] is None and r["recall"] == 0.0


def test_errors_are_excluded_from_metrics_but_counted():
    errors = [""] * 9 + ["cannot decode image"]
    g = m.evaluate_group(_frame(errors=errors), 0.5)
    assert g["counts"]["images"] == 10 and g["counts"]["scored"] == 9 and g["counts"]["errors"] == 1
    assert g["counts"]["real"] == 4 and g["counts"]["tn"] + g["counts"]["fp"] == 4


def test_per_generator_recall_and_per_real_source_fpr():
    gens = ["a", "a", "b", "b", "b", "cam1", "cam1", "cam2", "cam2", "cam2"]
    g = m.evaluate_group(_frame(generators=gens), 0.5)
    assert g["per_generator"] == {"a": {"images": 2, "recall": 1.0}, "b": {"images": 3, "recall": pytest.approx(1 / 3)}}
    assert g["per_real_source"] == {"cam1": {"images": 2, "fpr": 0.5}, "cam2": {"images": 3, "fpr": 0.0}}
    assert g["time_mean_s"] == pytest.approx(5.5) and g["peak_mem_mb"] == 100.0


def test_summarise_per_benchmark_and_all():
    df = pd.concat([_frame(), _frame().assign(benchmark="cf")])
    out = m.summarise(df, 0.5, ("core", "reddit", "cf"))
    assert list(out["probe"]) == ["score"] and list(out["probe"]["score"]) == ["core", "cf", "all"]
    assert out["probe"]["score"]["all"]["counts"]["images"] == 20
    assert out["probe"]["score"]["all"]["accuracy"] == pytest.approx(0.7)
    assert out["probe"]["score"]["all"]["coverage_mean_pct"] is None


def test_summarise_reports_each_aggregation_from_its_own_score_column():
    # mean = S; max_regular and max_all only ever raise a score, so they flag more images.
    max_regular = np.array([0.9, 0.8, 0.7, 0.6, 0.2, 0.6, 0.3, 0.2, 0.1, 0.05])   # one more AI caught
    max_all = np.array([0.9, 0.8, 0.7, 0.6, 0.55, 0.6, 0.7, 0.2, 0.1, 0.05])     # plus one AI, one real
    probe = _frame().assign(score_mean=S, score_max_regular=max_regular, score_max_all=max_all,
                            coverage_pct=[100.0] * 5 + [80.0] * 5)
    dino = _frame().assign(model="dinolizer", score=1 - S)
    df = pd.concat([probe, dino])
    out = m.summarise(df, 0.5, ("core",), {"probe": ("mean", "max_regular", "max_all"), "dinolizer": ("max",)})
    assert list(out["probe"]) == ["mean", "max_regular", "max_all"] and list(out["dinolizer"]) == ["max"]
    counts = {a: {k: out["probe"][a]["core"]["counts"][k] for k in ("tp", "fp", "tn", "fn")} for a in out["probe"]}
    assert counts == {"mean": {"tp": 3, "fp": 1, "tn": 4, "fn": 2},
                      "max_regular": {"tp": 4, "fp": 1, "tn": 4, "fn": 1},
                      "max_all": {"tp": 5, "fp": 2, "tn": 3, "fn": 0}}
    assert out["probe"]["max_regular"]["core"]["recall"] == pytest.approx(0.8)
    assert out["probe"]["max_all"]["core"]["precision"] == pytest.approx(5 / 7)
    assert out["probe"]["max_all"]["core"]["specificity"] == pytest.approx(0.6)
    assert out["probe"]["mean"]["core"] == m.evaluate_group(_frame().assign(coverage_pct=probe["coverage_pct"]), 0.5)
    assert out["probe"]["mean"]["all"]["coverage_mean_pct"] == pytest.approx(90.0)
    dino_alone = m.summarise(dino, 0.5, ("core",))["dinolizer"]["score"]
    assert out["dinolizer"]["max"] == dino_alone

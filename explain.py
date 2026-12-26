"""Interventional TreeSHAP for continuous Spark GBT splits on synthetic data."""
import json
from math import comb
from pathlib import Path
from time import perf_counter
import numpy as np
import pyarrow.parquet as pq
import shap


def load(name):
    fixture = np.load(f"artifacts/{name}.npz")
    rows = pq.read_table(f"artifacts/{name}/data").to_pylist()
    trees = []
    for i, weight in enumerate(fixture["weights"]):
        nodes = sorted([r["nodeData"] for r in rows if r["treeID"] == i],
                       key=lambda n: n["id"])
        assert [n["id"] for n in nodes] == list(range(len(nodes)))
        assert all(n["leftChild"] < 0 or n["split"]["numCategories"] == -1 for n in nodes)
        left = np.array([n["leftChild"] for n in nodes])
        trees.append(dict(
            children_left=left, children_default=left,
            children_right=np.array([n["rightChild"] for n in nodes]),
            features=np.array([n["split"]["featureIndex"] for n in nodes]),
            thresholds=np.array([n["split"]["leftCategoriesOrThreshold"][0]
                                 if n["leftChild"] >= 0 else 0. for n in nodes]),
            values=np.array([[weight*n["prediction"]] for n in nodes]),
            node_sample_weight=np.ones(len(nodes))))
    return {"trees": trees}, fixture["x"], fixture["raw"]


def brute(model, point, background):
    d = len(point)
    masks = (np.arange(2**d)[:, None] >> np.arange(d)) & 1
    hybrids = np.where(masks[:, None, :], point, background)
    means = model.predict(hybrids.reshape(-1, d)).reshape(len(masks), -1).mean(axis=1)
    return np.array([sum((means[i + (1 << j)]-means[i]) / (d*comb(d-1, int(m.sum())))
                         for i, m in enumerate(masks) if not m[j]) for j in range(d)])


def explain(model, background, x):
    masker = shap.maskers.Independent(background, max_samples=len(background))
    explainer = shap.TreeExplainer(model, data=masker, feature_perturbation="interventional")
    assert len(explainer.data) == len(background)
    start = perf_counter()
    phi = explainer.shap_values(x)
    return explainer, phi, perf_counter()-start


def jaccard(a, b, k):
    top = lambda v: np.argsort(-abs(v), axis=1, kind="stable")[:, :k]
    return float(np.mean([len(set(i)&set(j))/len(set(i)|set(j))
                          for i, j in zip(top(a), top(b))]))


report = {}
for name in ("full", "small"):
    model, x, raw = load(name)
    points = x[:1000]
    bg = x[1000:1100]
    exp, phi, seconds = explain(model, bg, points)
    error = float(max(abs(phi.sum(axis=1)+exp.expected_value-raw)))
    report[name+"_max_raw_error"] = error
    assert error < 1e-5, error
    if name == "small":
        delta = max(float(max(abs(brute(exp.model, p, bg)-v)))
                    for p, v in zip(points[:10], phi[:10]))
        assert delta < 1e-5, delta
        report["max_brute_error"] = delta
    else:
        _, other, _ = explain(model, x[1100:1200], points)
        for k in (5, 10):
            report[f"mean_jaccard_{k}"] = jaccard(phi, other, k)
        report["seconds_100"] = seconds
        report["seconds_500"] = explain(model, x[1000:1500], points)[2]
    print(report, flush=True)
Path("shap_results.json").write_text(json.dumps(report, indent=2)+"\n")

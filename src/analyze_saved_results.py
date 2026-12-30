"""从逐样本预测估计配对区间，并按访谈 URL 和回答长度分组分析。"""

import csv
import json
import re
from collections import Counter

import numpy as np
import pyarrow.parquet as pq

from data_io import OUTPUT, CONFIG, data_file


SEED = 20261119
N_BOOT = 2000
QE = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
QN = ["entailment", "not_entailment"]


def read(name):
    with (OUTPUT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def macro(y, p, k):
    scores = [2 * np.sum((y == i) & (p == i)) / max(1, np.sum(y == i) + np.sum(p == i))
              for i in range(k)]
    return float(np.mean(scores))


def compare(rows, a, b, labels):
    """按同一批样本配对比较，差值方向固定为 a 减 b。"""
    y = np.array([labels.index(r["gold"]) for r in rows])
    pa = np.array([labels.index(r[a]) for r in rows])
    pb = np.array([labels.index(r[b]) for r in rows])
    rng = np.random.default_rng(SEED)
    diffs = []
    # 每轮让两个模型使用同一组抽样索引，比较它们在相同样本上的 Macro-F1 差值。
    for _ in range(N_BOOT):
        ix = rng.integers(0, len(rows), len(rows))
        diffs.append(macro(y[ix], pa[ix], len(labels)) - macro(y[ix], pb[ix], len(labels)))
    return {
        "comparison": f"{a} minus {b}",
        "delta_macro_f1": macro(y, pa, len(labels)) - macro(y, pb, len(labels)),
        "paired_bootstrap_95_percentile_ci": np.quantile(diffs, [.025, .975]).tolist(),
        "both_correct": int(np.sum((pa == y) & (pb == y))),
        "a_only_correct": int(np.sum((pa == y) & (pb != y))),
        "b_only_correct": int(np.sum((pb == y) & (pa != y))),
        "both_wrong": int(np.sum((pa != y) & (pb != y))),
        "a_predictions": dict(Counter(r[a] for r in rows)),
        "b_predictions": dict(Counter(r[b] for r in rows)),
    }


def group_scores(rows, model):
    matrix = np.zeros((3, 3), dtype=int)
    for r in rows:
        matrix[QE.index(r["gold"]), QE.index(r[model + "_prediction"])] += 1
    tp = matrix.diagonal()
    f1 = 2 * tp / np.maximum(1, matrix.sum(axis=0) + matrix.sum(axis=1))
    return {"n": len(rows), "accuracy": float(tp.sum() / len(rows)),
            "macro_f1": float(f1.mean()), "confusion_matrix": matrix.tolist()}


def by_source_and_length(qe):
    train = pq.read_table(data_file("QEvasion", "train"), columns=["url"]).to_pylist()
    test = pq.read_table(data_file("QEvasion", "test"),
                         columns=["index", "url", "clarity_label", "interview_answer"]).to_pylist()
    lookup = {str(r["index"]): r for r in test}
    # 同一个访谈可包含多条问答。按非空 URL 判断来源是否重叠。
    urls = {(r["url"] or "").strip() for r in train} - {""}
    groups = {"overlap": [], "nonoverlap": []}
    common, lengths = set(), []
    for r in qe:
        original = lookup[r["source_index"]]
        assert r["gold"] == original["clarity_label"]
        url = (original["url"] or "").strip()
        groups["overlap" if url in urls else "nonoverlap"].append(r)
        if url in urls:
            common.add(url)
        lengths.append(len(re.findall(r"\b\w+\b", original["interview_answer"] or "")))
    models = ["tfidf", "minilm"]
    audit = {
        "revision": CONFIG["qe_revision"], "train_rows": len(train), "test_rows": len(test),
        "test_missing_url": sum(not r["url"] for r in test),
        "overlap_rows": len(groups["overlap"]), "overlap_ratio": len(groups["overlap"]) / len(qe),
        "overlap_unique_urls": len(common),
        "models": {m: {name: group_scores(rows, m) for name, rows in groups.items()} for m in models},
    }
    cuts = np.quantile(lengths, [.25, .5, .75])
    bucket_ids = np.searchsorted(cuts, lengths, side="left")
    buckets = []
    for i in range(4):
        idx = np.flatnonzero(bucket_ids == i)
        subset = [qe[j] for j in idx]
        buckets.append({
            "bucket": i + 1,
            "range_min": min(lengths[j] for j in idx), "range_max": max(lengths[j] for j in idx),
            "support": {lab: sum(row["gold"] == lab for row in subset) for lab in QE},
            "models": {m: group_scores(subset, m) for m in models},
        })
    return {"url_audit": audit, "length_quartile_cutoffs": cuts.tolist(), "length_buckets": buckets}


def main():
    qe = read("predictions_qe_test.csv")
    qn = read("predictions_qnli_validation.csv")
    result = {
        "seed": SEED, "resamples": N_BOOT,
        "caveat": "Intervals quantify evaluation-sample uncertainty conditional on fitted models.",
        "source": compare(qe, "tfidf_prediction", "minilm_prediction", QE),
        "target_tfidf": compare(qn, "tfidf_adapted_prediction", "tfidf_direct_prediction", QN),
        "target_minilm": compare(qn, "minilm_adapted_prediction", "minilm_direct_prediction", QN),
        **by_source_and_length(qe),
    }
    (OUTPUT / "secondary_analysis.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Shared interview URLs:", result["url_audit"]["overlap_unique_urls"])
    for name in ["source", "target_tfidf", "target_minilm"]:
        print(name, "95% CI", result[name]["paired_bootstrap_95_percentile_ci"])


if __name__ == "__main__":
    main()

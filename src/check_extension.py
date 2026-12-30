"""仅用标准库，从逐条预测核对两组 QNLI 标注量实验。"""

import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1] / "results"
LABELS = ("entailment", "not_entailment")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def scores_from_predictions(rows, column):
    # 0 为含答案，1 为不含答案。每一类分别计算 F1，再等权平均。
    cm = Counter((int(r["gold"]), int(r[column])) for r in rows)
    assert all(g in (0, 1) and p in (0, 1) for g, p in cm)
    scores = {"accuracy": (cm[0, 0] + cm[1, 1]) / len(rows)}
    for i, label in enumerate(LABELS):
        tp = cm[i, i]
        actual = tp + cm[i, 1 - i]
        predicted = tp + cm[1 - i, i]
        scores[label + "_precision"] = tp / max(1, predicted)
        scores[label + "_recall"] = tp / max(1, actual)
        scores[label + "_f1"] = 2 * tp / max(1, actual + predicted)
        scores[label + "_support"] = actual
    scores["macro_f1"] = mean(scores[c + "_f1"] for c in LABELS)
    return scores


def main(root=ROOT):
    if not __debug__:
        raise RuntimeError("请去掉 -O，保留逐项断言。")
    folder = root / "extension_results"
    predictions = read(folder / "predictions.csv")
    validation = read(root / "predictions_qnli_validation.csv")
    runs = read(folder / "data_efficiency_runs.csv")
    summary = read(folder / "data_efficiency_summary.csv")
    assert len(predictions) == len(validation) == 5463
    assert len({r["source_index"] for r in predictions}) == 5463
    assert len(runs) == 14 and len(summary) == 6
    for row, ref in zip(predictions, validation):
        assert row["source_index"] == ref["source_index"]
        assert LABELS[int(row["gold"])] == ref["gold"]
        # 只有固定适配池的 100% 与迁移实验使用同一批 5,000 条样本。
        assert LABELS[int(row["pool_pct100_seed42"])] == ref["tfidf_adapted_prediction"]

    config = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))
    for scope, total in (("full", 104743), ("pool", config["qnli_train_sample"])):
        previous = None
        for pct in (10, 30, 100):
            group = [r for r in runs if r["scope"] == scope and int(r["pct"]) == pct]
            seeds = [config["seed"]] if pct == 100 else config["subset_seeds"]
            assert sorted(int(r["seed"]) for r in group) == sorted(seeds)
            n = total * pct // 100
            for run in group:
                tag = f"{scope}_pct{pct}_seed{run['seed']}"
                assert int(run["n_train"]) == n
                for key, value in scores_from_predictions(predictions, tag).items():
                    assert math.isclose(value, float(run[key]), abs_tol=1e-12), (tag, key)

            row, = [r for r in summary if r["scope"] == scope and int(r["pct"]) == pct]
            assert int(row["runs"]) == len(group) and int(row["n_train"]) == n
            for key in ("accuracy", "macro_f1"):
                values = [float(r[key]) for r in group]
                assert math.isclose(mean(values), float(row[key + "_mean"]), abs_tol=1e-12)
                if len(values) == 1:
                    assert not row[key + "_std"]
                else:
                    assert math.isclose(stdev(values), float(row[key + "_std"]), abs_tol=1e-12)
            for c in LABELS:
                avg = mean(float(r[c + "_f1"]) for r in group)
                assert math.isclose(avg, float(row["f1_" + c]), abs_tol=1e-12)

            current = float(row["macro_f1_mean"])
            if previous is None:
                assert not row["gain_per_1000"]
            else:
                last_n, last_score = previous
                gain = 1000 * (current - last_score) / (n - last_n)
                assert math.isclose(gain, float(row["gain_per_1000"]), abs_tol=1e-12)
            previous = n, current
            print(f"PASS {scope} {pct:>3}%  n={n:>6}  runs={len(group)}  Macro-F1={current:.6f}")


if __name__ == "__main__":
    main()

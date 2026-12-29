"""由逐样本预测核对七次标注量实验。只使用 Python 标准库。"""
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1] / "results"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main(root=ROOT):
    folder = root / "extension_results"
    runs = read(folder / "data_efficiency_runs.csv")
    combined = read(folder / "predictions.csv")
    validation = read(root / "predictions_qnli_validation.csv")
    assert len(runs) == 7 and len(combined) == len(validation) == 5463
    # 100% 组与主实验使用相同的训练样本和 TF-IDF 配置，逐条预测应一致。
    assert all((a["source_index"], a["gold"], a["pct100_seed42"]) ==
               (b["source_index"], b["gold"], b["tfidf_adapted_prediction"])
               for a, b in zip(combined, validation))
    scores, accuracies = {}, {}
    for row in runs:
        pct = int(float(row["fraction"]) * 100)
        seed = int(row["subset_seed"])
        column = f"pct{pct}_seed{seed}"
        preds = [{"gold": r["gold"], "prediction": r[column]} for r in combined]
        f1=[]
        for label in ['entailment','not_entailment']:
            tp=sum(r['gold']==label and r['prediction']==label for r in preds)
            fp=sum(r['gold']!=label and r['prediction']==label for r in preds)
            fn=sum(r['gold']==label and r['prediction']!=label for r in preds)
            f1.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
        acc=sum(r['gold']==r['prediction'] for r in preds)/len(preds)
        assert math.isclose(acc,float(row['accuracy']),abs_tol=1e-12)
        assert math.isclose(mean(f1),float(row['macro_f1']),abs_tol=1e-12)
        scores.setdefault(pct, []).append(mean(f1))
        accuracies.setdefault(pct, []).append(acc)
        print(f"PASS {pct}% seed={seed}: Macro-F1={mean(f1):.6f}")

    summary = read(folder / "data_efficiency_summary.csv")
    assert len(summary) == 3 and set(scores) == {10, 30, 100}
    for row in summary:
        pct = int(float(row["fraction"]) * 100)
        assert len(scores[pct]) == int(row["runs"]) == (1 if pct == 100 else 3)
        for metric, data in [("macro_f1", scores[pct]), ("accuracy", accuracies[pct])]:
            assert math.isclose(mean(data), float(row[metric + "_mean"]), abs_tol=1e-12)
            if len(data) > 1:
                assert math.isclose(stdev(data), float(row[metric + "_std"]), abs_tol=1e-12)
            else:
                assert not row[metric + "_std"]
    report = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
    assert math.isclose(scores[100][0], report["transfer"]["tfidf_adapted"]["macro_f1"], abs_tol=1e-12)
    print("PASS summary means/stds and original 100% cross-check")


if __name__ == "__main__":
    main()

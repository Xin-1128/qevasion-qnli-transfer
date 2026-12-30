"""独立核对主实验、分段实验和标注量实验。无需安装训练依赖。"""

import json
import math
from collections import Counter
from pathlib import Path

import check_extension
from check_extension import read


DEFAULT = Path(__file__).resolve().parents[1] / "results"
QE = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
QN = ["entailment", "not_entailment"]


def check(rows, column, labels, reference, model, constant=None):
    counts = Counter((r["gold"], r[column] if column else constant) for r in rows)
    # 行对应真实类别，列对应预测类别。行和与列和分别用于计算召回率和精确率。
    matrix = [[counts[g, p] for p in labels] for g in labels]
    assert matrix == reference["confusion_matrix"]
    assert sum(map(sum, matrix)) == len(rows)
    accuracy = sum(matrix[i][i] for i in range(len(labels))) / len(rows)
    f1 = []
    for i, label in enumerate(labels):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted = sum(line[i] for line in matrix)
        prec = tp / max(1, predicted)
        rec = tp / max(1, support)
        f1.append(2 * tp / max(1, predicted + support))
        for name, value in [("precision", prec), ("recall", rec), ("f1", f1[-1]), ("support", support)]:
            assert math.isclose(value, reference["per_class"][label][name], abs_tol=1e-12)
    # 各类别的 F1 等权平均，使样本少的类别也有相同权重。
    macro_f1 = sum(f1) / len(labels)
    assert math.isclose(accuracy, reference["accuracy"], abs_tol=1e-12)
    assert math.isclose(macro_f1, reference["macro_f1"], abs_tol=1e-12)
    print(f"PASS {model:<24} n={len(rows):4}  Accuracy={accuracy:.6f}  Macro-F1={macro_f1:.6f}")


def main(root=DEFAULT):
    if not __debug__:
        raise RuntimeError("请去掉 -O，保留逐项断言。")

    def load(name):
        return json.loads((root / name).read_text(encoding="utf-8"))

    qe = read(root / "predictions_qe_test.csv")
    qn = read(root / "predictions_qnli_validation.csv")
    chunked = read(root / "chunked" / "predictions_qe_test.csv")
    metrics = load("metrics.json")
    audit = load("data_audit.json")
    source = metrics["source"]
    assert len(qe) == len({r["source_index"] for r in qe}) == audit["qe_test"]["rows"] == 308
    assert len(qn) == len({r["source_index"] for r in qn}) == audit["qnli_validation"]["rows"] == 5463
    majority = Counter(audit["qe_train"]["labels"]).most_common(1)[0][0]
    check(qe, None, QE, source["majority"]["test"], "QEvasion majority", majority)
    # 从各自的开发集得分找回最优配置，不按测试集表现挑选模型。
    for family in ("tfidf", "minilm"):
        candidates = [k for k in source if k.startswith(family)]
        best = max(candidates, key=lambda k: source[k]["dev"]["macro_f1"])
        check(qe, family + "_prediction", QE, source[best]["test"], f"QEvasion {family}")
    assert [(r["source_index"], r["gold"]) for r in qe] == [(r["source_index"], r["gold"]) for r in chunked]
    check(chunked, "prediction", QE, load("chunked/metrics.json")["test"], "QEvasion chunked MiniLM")
    coverage = load("chunked/chunk_audit.json")
    assert coverage["all_tokens_covered"] and coverage["single_chunk_max_abs_diff"] < 2e-5
    for name, scores in metrics["transfer"].items():
        check(qn, name + "_prediction", QN, scores, "QNLI " + name)
    # 主表用于快速查看，逐类指标和混淆矩阵保存在 JSON 中。
    expected = {k: v["test"] for k, v in source.items() if "test" in v}
    expected.update(metrics["transfer"])
    table = read(root / "metrics.csv")
    assert len(table) == len(expected) == 7
    for row in table:
        scores = expected.pop(row["model"])
        for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
            assert math.isclose(float(row[key]), scores[key], abs_tol=1e-12)

    selected = "minilm" if metrics["selected_by_dev"].startswith("minilm") else "tfidf"
    by_id = {r["source_index"]: r for r in qe}
    cases = load("error_analysis.json")["examples"]
    assert len(cases) == len({case["source_index"] for case in cases}) == 5
    for case in cases:
        row = by_id[str(case["source_index"])]
        assert row["gold"] == case["gold"] != case["prediction"] == row[selected + "_prediction"]
    print("PASS five error cases", [r["source_index"] for r in cases])
    check_extension.main(root)


if __name__ == "__main__":
    main()

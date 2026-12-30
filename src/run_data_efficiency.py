"""在 QNLI 官方训练集和固定适配池上分别测量标注量的影响。"""

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from data_io import CONFIG, OUTPUT, read_dataset
from run_experiment import (
    QNLI_CLASSES, adapt_qnli, evaluate, fit_stats, joined, qnli_pool, tfidf_pipeline,
)

OUT = OUTPUT / "extension_results"


def subsets(pool):
    """小比例分别抽三次。100% 只有一份数据，只拟合一次。"""
    for pct in (10, 30, 100):
        seeds = CONFIG["subset_seeds"] if pct < 100 else [CONFIG["seed"]]
        for seed in seeds:
            if pct == 100:
                part = pool
            else:
                chosen, _ = train_test_split(
                    np.arange(len(pool)), train_size=pct / 100,
                    stratify=pool.label, random_state=seed,
                )
                part = pool.iloc[chosen]
            yield pct, seed, part


def summarize(rows):
    runs = pd.DataFrame(rows)
    # 两组的分母不同，均值、样本标准差和每千条收益都在各自组内计算。
    summary = runs.groupby(["scope", "pct", "n_train"]).agg(
        runs=("seed", "size"),
        accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
        f1_entailment=("entailment_f1", "mean"),
        f1_not_entailment=("not_entailment_f1", "mean"),
    ).reset_index()
    groups = summary.groupby("scope")
    summary["gain_per_1000"] = (
        1000 * groups["macro_f1_mean"].diff() / groups["n_train"].diff()
    )
    runs.to_csv(OUT / "data_efficiency_runs.csv", index=False)
    summary.to_csv(OUT / "data_efficiency_summary.csv", index=False)
    print(summary[["scope", "pct", "n_train", "macro_f1_mean", "macro_f1_std"]].to_string(index=False))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = read_dataset("QNLI")
    full, valid = adapt_qnli(data["train"]), adapt_qnli(data["validation"])
    assert len(full) == 104743 and len(valid) == 5463
    texts = joined(valid)
    # 用数据集原始编码保存 14 列预测。0 为含答案，1 为不含答案。
    codes = {label: i for i, label in enumerate(QNLI_CLASSES)}
    predictions = pd.DataFrame({"source_index": valid.source_index, "gold": valid.label.map(codes)})
    rows, indices = [], {}
    for scope, pool in [("full", full), ("pool", qnli_pool(full))]:
        for pct, seed, part in subsets(pool):
            tag = f"{scope}_pct{pct}_seed{seed}"
            indices[tag] = part.source_index.astype(int).tolist()
            assert len(set(indices[tag])) == len(part) == len(pool) * pct // 100

            # 每次重建词表，验证集不参与 IDF 估计。只有抽样种子变化，分类器种子固定。
            model = tfidf_pipeline((1, 2), "balanced")
            model.fit(joined(part), part.label)
            pred = model.predict(texts)
            predictions[tag] = [codes[label] for label in pred]
            scores = evaluate(valid.label, pred, QNLI_CLASSES)
            row = {
                "scope": scope, "pct": pct, "seed": seed, "n_train": len(part),
                "n_entailment": int((part.label == "entailment").sum()),
                **fit_stats(model), "accuracy": scores["accuracy"], "macro_f1": scores["macro_f1"],
            }
            for label, metrics in scores["per_class"].items():
                for name, value in metrics.items():
                    row[f"{label}_{name}"] = value
            rows.append(row)
            print(f"{tag}  n={len(part):>6}  Macro-F1={scores['macro_f1']:.6f}", flush=True)

    # 核查同一抽样种子下的样本包含关系。训练索引只保存在本地。
    for scope in ("full", "pool"):
        for seed in CONFIG["subset_seeds"]:
            assert set(indices[f"{scope}_pct10_seed{seed}"]) < set(indices[f"{scope}_pct30_seed{seed}"])
    (OUT / "train_indices.json").write_text(json.dumps(indices), encoding="utf-8")
    predictions.to_csv(OUT / "predictions.csv", index=False)
    summarize(rows)


if __name__ == "__main__":
    main()

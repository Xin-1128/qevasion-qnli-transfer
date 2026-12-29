"""QNLI 标注量实验。100% 对应固定的 5,000 条适配样本。"""

from __future__ import annotations

import json
import platform
from collections import Counter

import datasets
import numpy as np
import pandas as pd
import sklearn
from data_io import CONFIG, OUTPUT, read_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


OUT = OUTPUT / "extension_results"
SEED = CONFIG["seed"]
QNLI_REVISION = CONFIG["qnli_revision"]
CLASSES = ["entailment", "not_entailment"]
POOL_SIZE = CONFIG["qnli_train_sample"]
FRACTIONS = [0.1, 0.3, 1.0]
SUBSET_SEEDS = [42, 43, 44]


def adapt(split):
    df = split.to_pandas()
    return pd.DataFrame({
        "source_index": df["idx"].astype(int),
        "text_a": df["question"].fillna("").astype(str),
        "text_b": df["sentence"].fillna("").astype(str),
        "label": np.array(CLASSES, dtype=object)[df["label"].to_numpy(dtype=int)],
    })


def score(gold, pred):
    p, r, f, n = precision_recall_fscore_support(
        gold, pred, labels=CLASSES, average=None, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(gold, pred)),
        "macro_f1": float(np.mean(f)),
        "per_class": {
            name: {"precision": float(p[i]), "recall": float(r[i]),
                   "f1": float(f[i]), "support": int(n[i])}
            for i, name in enumerate(CLASSES)
        },
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    qnli = read_dataset("QNLI")
    full = adapt(qnli["train"])
    valid = adapt(qnli["validation"])
    # 用与主实验相同的种子和类别比例抽取 5,000 条样本，三组实验共用这个样本池。
    pool_idx, _ = train_test_split(
        np.arange(len(full)), train_size=POOL_SIZE,
        stratify=full.label, random_state=SEED,
    )
    pool = full.iloc[pool_idx].reset_index(drop=True)
    assert len(pool) == POOL_SIZE and len(valid) == 5463

    def joined(df):
        return (df.text_a + " [SEP] " + df.text_b).tolist()

    rows, detail = [], []
    predictions = valid[["source_index", "label"]].rename(columns={"label": "gold"}).copy()
    for fraction in FRACTIONS:
        # 10% 和 30% 各抽三次以估计波动。100% 用完整样本池一次，标准差留空。
        for subset_seed in (SUBSET_SEEDS if fraction < 1 else [SEED]):
            if fraction == 1:
                part = pool
            else:
                selected, _ = train_test_split(
                    np.arange(len(pool)), train_size=fraction,
                    stratify=pool.label, random_state=subset_seed,
                )
                part = pool.iloc[selected]
            # 每次只用当前子集建立词表，避免小样本实验提前看到其余训练文本。
            model = Pipeline([
                ("tfidf", TfidfVectorizer(
                    ngram_range=(1, 2), max_features=35000,
                    min_df=2, sublinear_tf=True, lowercase=True,
                )),
                ("lr", LogisticRegression(
                    C=1.0, class_weight="balanced", max_iter=1500,
                    random_state=SEED,
                )),
            ])
            model.fit(joined(part), part.label)
            pred = model.predict(joined(valid))
            metrics = score(valid.label, pred)
            row = {"fraction": fraction, "n_train": len(part),
                   "subset_seed": subset_seed,
                   "accuracy": metrics["accuracy"],
                   "macro_f1": metrics["macro_f1"],
                   "f1_entailment": metrics["per_class"]["entailment"]["f1"],
                   "f1_not_entailment": metrics["per_class"]["not_entailment"]["f1"]}
            rows.append(row)
            detail.append({**row, "train_label_counts": dict(Counter(part.label)),
                           "metrics": metrics,
                           "train_source_indices": part.source_index.astype(int).tolist()})
            print(f"fraction={fraction:.0%}, seed={subset_seed}, "
                  f"n={len(part)}, macro-F1={metrics['macro_f1']:.4f}", flush=True)
            predictions[f"pct{int(fraction * 100)}_seed{subset_seed}"] = pred

    predictions.to_csv(OUT / "predictions.csv", index=False, encoding="utf-8-sig")
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "data_efficiency_runs.csv", index=False,
                 encoding="utf-8-sig")
    summary = frame.groupby(["fraction", "n_train"]).agg(
        runs=("macro_f1", "size"),
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
        f1_entailment_mean=("f1_entailment", "mean"),
        f1_not_entailment_mean=("f1_not_entailment", "mean"),
    ).reset_index()
    summary.to_csv(OUT / "data_efficiency_summary.csv", index=False,
                   encoding="utf-8-sig")
    (OUT / "data_efficiency_detail.json").write_text(
        json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "extension_manifest.json").write_text(json.dumps({
        "dataset": "nyu-mll/glue", "config": "qnli",
        "revision": QNLI_REVISION, "pool_size": POOL_SIZE,
        "pool_seed": SEED, "subset_seeds": SUBSET_SEEDS,
        "validation_size": len(valid),
        "validation_label_counts": dict(Counter(valid.label)),
        "pool_label_counts": dict(Counter(pool.label)),
        "python": platform.python_version(),
        "datasets": datasets.__version__, "sklearn": sklearn.__version__,
        "pandas": pd.__version__, "numpy": np.__version__,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

"""QEvasion 回答清晰度三分类与 QNLI 跨任务迁移。"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import time
from collections import Counter

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import sklearn
import torch
from data_io import CONFIG, OUTPUT, read_dataset
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline


ROOT = OUTPUT
SEED = CONFIG["seed"]
CLASSES = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
QNLI_CLASSES = ["entailment", "not_entailment"]


def log(message: str) -> None:
    print(message, flush=True)


def save_json(name: str, obj) -> None:
    (ROOT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def words(text: str) -> int:
    return len(re.findall(r"\b\w+\b", str(text), flags=re.UNICODE))


def adapt_qe(ds) -> pd.DataFrame:
    # 两个任务都保留原始样本编号，方便从预测表查回具体问答或证据句。
    df = ds.to_pandas()
    return pd.DataFrame({
        "text_a": df["question"].fillna("").astype(str),
        "text_b": df["interview_answer"].fillna("").astype(str),
        "label": df["clarity_label"].astype(str),
        "group": df["title"].fillna("").astype(str),
        "president": df["president"].fillna("").astype(str),
        "evasion_label": df["evasion_label"].fillna("").astype(str),
        "date": df["date"].fillna("").astype(str),
        "source_index": df["index"],
    })


def adapt_qnli(ds) -> pd.DataFrame:
    df = ds.to_pandas()
    return pd.DataFrame({
        "text_a": df["question"].fillna("").astype(str),
        "text_b": df["sentence"].fillna("").astype(str),
        "label": np.array(QNLI_CLASSES, dtype=object)[df["label"].to_numpy(dtype=int)],
        "group": "",
        "source_index": df["idx"],
    })


def joined(df: pd.DataFrame) -> list[str]:
    return (df.text_a + CONFIG["text_separator"] + df.text_b).tolist()


def evaluate(y_true, y_pred, labels) -> dict:
    p, r, f, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    mp, mr, mf, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(mp),
        "macro_recall": float(mr),
        "macro_f1": float(mf),
        "per_class": {
            label: {"support": int(support[i]), "precision": float(p[i]),
                    "recall": float(r[i]), "f1": float(f[i])}
            for i, label in enumerate(labels)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def audit(raw_train, raw_test, train, test, qtrain, qval) -> dict:
    out = {}
    for name, raw, df in [("qe_train", raw_train, train), ("qe_test", raw_test, test)]:
        pair = (df.text_a + "\0" + df.text_b)
        out[name] = {
            "rows": len(df),
            "field_types": {k: str(v) for k, v in raw.features.items()},
            "missing": {k: int(pd.Series(raw[k]).isna().sum()) for k in
                        ["question", "interview_answer", "clarity_label", "evasion_label", "president", "title", "date"]},
            "empty_question": int((df.text_a.str.strip() == "").sum()),
            "empty_answer": int((df.text_b.str.strip() == "").sum()),
            "duplicate_pairs": int(pair.duplicated().sum()),
            "question_words_mean": float(df.text_a.map(words).mean()),
            "answer_words_mean": float(df.text_b.map(words).mean()),
            "answer_words_p95": float(df.text_b.map(words).quantile(0.95)),
            "labels": dict(Counter(df.label)),
            "evasion_labels": dict(Counter(df.evasion_label)),
            "presidents": dict(Counter(df.president)),
            "unique_titles": int(df.group.nunique()),
        }
    out["qe_title_overlap_train_test"] = (
        None if out["qe_test"]["missing"]["title"] else len(set(train.group) & set(test.group))
    )
    out["qe_exact_pair_overlap_train_test"] = len(
        set(train.text_a + "\0" + train.text_b) & set(test.text_a + "\0" + test.text_b)
    )
    for name, df in [("qnli_train_sample", qtrain), ("qnli_validation", qval)]:
        out[name] = {
            "rows": len(df), "missing": int(df[["text_a", "text_b", "label"]].isna().any(axis=1).sum()),
            "question_words_mean": float(df.text_a.map(words).mean()),
            "answer_words_mean": float(df.text_b.map(words).mean()),
            "labels": dict(Counter(df.label)),
        }
    return out


def tfidf_pipeline(ngram_range, class_weight):
    return Pipeline([
        ("vectorizer", TfidfVectorizer(ngram_range=ngram_range, max_features=CONFIG["tfidf_max_features"],
                                       min_df=CONFIG["tfidf_min_df"], sublinear_tf=True, lowercase=True)),
        ("classifier", LogisticRegression(C=1.0, class_weight=class_weight,
                                          max_iter=CONFIG["lr_max_iter"], random_state=SEED)),
    ])


def embedding_features(model, frames: list[pd.DataFrame]):
    all_texts = []
    seen = set()
    for df in frames:
        for text in list(df.text_a) + list(df.text_b):
            if text not in seen:
                seen.add(text)
                all_texts.append(text)
    log(f"Encoding {len(all_texts)} unique texts with {CONFIG['encoder']}")
    vectors = model.encode(all_texts, batch_size=CONFIG["encoder_batch_size"],
                           show_progress_bar=False, normalize_embeddings=True,
                           convert_to_numpy=True)
    lookup = {text: vectors[i] for i, text in enumerate(all_texts)}
    output = []
    for df in frames:
        a = np.stack([lookup[t] for t in df.text_a]).astype(np.float32)
        b = np.stack([lookup[t] for t in df.text_b]).astype(np.float32)
        # 保留两段文本的向量，再用绝对差和逐元素乘积描述它们的关系。
        output.append(np.concatenate([a, b, np.abs(a-b), a*b], axis=1))
    return output


def error_analysis(df, pred):
    out = df.copy()
    out["prediction"] = pred
    out["correct"] = out.label == out.prediction
    out["answer_words"] = out.text_b.map(words)
    by_president = {}
    for name, part in out[out.president != ""].groupby("president"):
        by_president[name] = {"n": len(part), "accuracy": float(part.correct.mean()),
                              "macro_f1": float(f1_score(part.label, part.prediction,
                                                          labels=CLASSES, average="macro", zero_division=0))}
    out["length_bucket"] = pd.qcut(out.answer_words, q=4, duplicates="drop")
    by_length = {str(bucket): {"n": len(part), "accuracy": float(part.correct.mean())}
                 for bucket, part in out.groupby("length_bucket", observed=True)}
    errors = out.loc[~out.correct].copy()
    # 优先从不同误判类型中各选一例，避免五个案例集中在同一种错误上。
    chosen = []
    for gold, predicted in [("Ambivalent", "Clear Reply"), ("Clear Reply", "Ambivalent"),
                            ("Clear Non-Reply", "Ambivalent"), ("Ambivalent", "Clear Non-Reply"),
                            ("Clear Reply", "Clear Non-Reply")]:
        subset = errors[(errors.label == gold) & (errors.prediction == predicted)]
        if len(subset):
            chosen.append(subset.iloc[0])
    for _, row in errors.iterrows():
        if len(chosen) >= 5:
            break
        if row.source_index not in [r.source_index for r in chosen]:
            chosen.append(row)
    examples = [{"source_index": int(r.source_index), "question": r.text_a,
                 "answer": r.text_b, "gold": r.label, "prediction": r.prediction,
                 "president": r.president, "answer_words": int(r.answer_words)} for r in chosen]
    return {"by_president": by_president, "by_answer_length_quartile": by_length,
            "examples": examples, "total_errors": len(errors)}


def main():
    started = time.time()
    ROOT.mkdir(exist_ok=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(8)
    log(f"Python {sys.version.split()[0]}, torch {torch.__version__}, sklearn {sklearn.__version__}; seed={SEED}")

    qe = read_dataset("QEvasion")
    qnli = read_dataset("QNLI")
    train, test = adapt_qe(qe["train"]), adapt_qe(qe["test"])
    q_all = adapt_qnli(qnli["train"])
    selected, _ = train_test_split(np.arange(len(q_all)), train_size=CONFIG["qnli_train_sample"],
                                   stratify=q_all.label, random_state=SEED)
    qtrain = q_all.iloc[selected].reset_index(drop=True)
    qval = adapt_qnli(qnli["validation"])
    audit_data = audit(qe["train"], qe["test"], train, test, qtrain, qval)
    save_json("data_audit.json", audit_data)
    log(f"QEvasion train={len(train)}, test={len(test)}; QNLI sampled train={len(qtrain)}, validation={len(qval)}")
    log(f"QEvasion test/train title overlap={audit_data['qe_title_overlap_train_test']} (None means test metadata absent)")

    # 按访谈标题分组，避免同一场访谈的问答同时用于拟合和调参。
    group_split = GroupShuffleSplit(n_splits=1, test_size=CONFIG["source_dev_fraction"], random_state=SEED)
    fit_idx, dev_idx = next(group_split.split(train, groups=train.group))
    fit, dev = train.iloc[fit_idx], train.iloc[dev_idx]
    assert not (set(fit.group) & set(dev.group))
    log(f"Source development split by title: fit={len(fit)}, dev={len(dev)}")

    source_results = {}
    best_tfidf = None
    best_tfidf_score = -1.0
    for ngram in [(1, 1), (1, 2)]:
        for weight in [None, "balanced"]:
            key = f"tfidf_{ngram[1]}gram_{weight or 'none'}"
            pipe = tfidf_pipeline(ngram, weight)
            pipe.fit(joined(fit), fit.label)
            m = evaluate(dev.label, pipe.predict(joined(dev)), CLASSES)
            source_results[key] = {"dev": m, "config": {"ngram_range": ngram, "class_weight": weight}}
            log(f"{key} dev macro-F1={m['macro_f1']:.4f}")
            if m["macro_f1"] > best_tfidf_score:
                best_tfidf_score, best_tfidf = m["macro_f1"], (ngram, weight, key)
    tfidf = tfidf_pipeline(best_tfidf[0], best_tfidf[1])
    tfidf.fit(joined(train), train.label)
    tfidf_pred = tfidf.predict(joined(test))
    source_results[best_tfidf[2]]["test"] = evaluate(test.label, tfidf_pred, CLASSES)
    log(f"Best TF-IDF test macro-F1={source_results[best_tfidf[2]]['test']['macro_f1']:.4f}")

    log("Loading frozen pretrained sentence encoder")
    encoder = SentenceTransformer(CONFIG["encoder"], device="cpu",
                                  revision=CONFIG["encoder_revision"])
    encoder.max_seq_length = CONFIG["encoder_max_tokens"]
    xtrain, xtest, xqtrain, xqval = embedding_features(encoder, [train, test, qtrain, qval])
    best_embedding = None
    best_embedding_score = -1.0
    for weight in [None, "balanced"]:
        key = f"minilm_lr_{weight or 'none'}"
        clf = LogisticRegression(C=1.0, class_weight=weight, max_iter=CONFIG["lr_max_iter"], random_state=SEED)
        clf.fit(xtrain[fit_idx], fit.label)
        m = evaluate(dev.label, clf.predict(xtrain[dev_idx]), CLASSES)
        source_results[key] = {"dev": m, "config": {"class_weight": weight, "feature_dim": int(xtrain.shape[1])}}
        log(f"{key} dev macro-F1={m['macro_f1']:.4f}")
        if m["macro_f1"] > best_embedding_score:
            best_embedding_score, best_embedding = m["macro_f1"], (weight, key)
    embedding_clf = LogisticRegression(C=1.0, class_weight=best_embedding[0],
                                       max_iter=CONFIG["lr_max_iter"], random_state=SEED)
    embedding_clf.fit(xtrain, train.label)
    emb_pred = embedding_clf.predict(xtest)
    source_results[best_embedding[1]]["test"] = evaluate(test.label, emb_pred, CLASSES)
    log(f"Frozen encoder test macro-F1={source_results[best_embedding[1]]['test']['macro_f1']:.4f}")

    majority = train.label.mode().iat[0]
    majority_result = evaluate(test.label, [majority] * len(test), CLASSES)
    source_results["majority"] = {"test": majority_result, "config": {"label": majority}}
    # 根据开发集 Macro-F1 选择用于误判分析的模型，测试集仅用于最终评价。
    selected_key = best_embedding[1] if best_embedding_score > best_tfidf_score else best_tfidf[2]
    selected_pred = emb_pred if selected_key == best_embedding[1] else tfidf_pred
    error_data = error_analysis(test, selected_pred)
    save_json("error_analysis.json", error_data)

    pred_df = test[["source_index", "label"]].rename(columns={"label": "gold"}).copy()
    pred_df["tfidf_prediction"] = tfidf_pred
    pred_df["minilm_prediction"] = emb_pred
    pred_df.to_csv(ROOT / "predictions_qe_test.csv", index=False, encoding="utf-8-sig")

    transfer_results = {}
    q_gold = qval.label.to_numpy()
    # 直接映射只作对照。回答清晰并不意味着证据句包含答案。
    to_qnli = CONFIG["direct_transfer_mapping"]
    direct_tfidf = np.array([to_qnli[p] for p in tfidf.predict(joined(qval))])
    direct_emb = np.array([to_qnli[p] for p in embedding_clf.predict(xqval)])
    transfer_results["tfidf_direct"] = evaluate(q_gold, direct_tfidf, QNLI_CLASSES)
    transfer_results["minilm_direct"] = evaluate(q_gold, direct_emb, QNLI_CLASSES)
    log(f"Direct QNLI macro-F1 TF-IDF={transfer_results['tfidf_direct']['macro_f1']:.4f}, encoder={transfer_results['minilm_direct']['macro_f1']:.4f}")

    # 沿用源任务选出的超参数，改用 QNLI 标注训练分类器，在同一验证集上比较。
    q_tfidf = tfidf_pipeline(best_tfidf[0], best_tfidf[1])
    q_tfidf.fit(joined(qtrain), qtrain.label)
    q_tf_pred = q_tfidf.predict(joined(qval))
    transfer_results["tfidf_adapted"] = evaluate(q_gold, q_tf_pred, QNLI_CLASSES)
    q_embedding = LogisticRegression(C=1.0, class_weight=best_embedding[0],
                                     max_iter=CONFIG["lr_max_iter"], random_state=SEED)
    q_embedding.fit(xqtrain, qtrain.label)
    q_emb_pred = q_embedding.predict(xqval)
    transfer_results["minilm_adapted"] = evaluate(q_gold, q_emb_pred, QNLI_CLASSES)
    log(f"Adapted QNLI macro-F1 TF-IDF={transfer_results['tfidf_adapted']['macro_f1']:.4f}, encoder={transfer_results['minilm_adapted']['macro_f1']:.4f}")

    qpred = qval[["source_index", "label"]].rename(columns={"label": "gold"}).copy()
    qpred["tfidf_direct_prediction"] = direct_tfidf
    qpred["minilm_direct_prediction"] = direct_emb
    qpred["tfidf_adapted_prediction"] = q_tf_pred
    qpred["minilm_adapted_prediction"] = q_emb_pred
    qpred.to_csv(ROOT / "predictions_qnli_validation.csv", index=False, encoding="utf-8-sig")

    elapsed = time.time() - started
    metrics = {
        "source_dev_split": {"fit": len(fit), "dev": len(dev), "group": "title", "seed": SEED},
        "source": source_results,
        "selected_by_dev": selected_key,
        "transfer": transfer_results,
        "elapsed_seconds": elapsed,
    }
    save_json("metrics.json", metrics)
    rows = []
    for name, result in source_results.items():
        if "test" in result:
            rows.append({"dataset": "QEvasion test", "model": name,
                         **{k: v for k, v in result["test"].items() if isinstance(v, float)}})
    for name, result in transfer_results.items():
        rows.append({"dataset": "QNLI validation", "model": name,
                     **{k: v for k, v in result.items() if isinstance(v, float)}})
    pd.DataFrame(rows).to_csv(ROOT / "metrics.csv", index=False, encoding="utf-8-sig")
    log(f"Completed in {elapsed:.1f}s. Source classifier selected by dev: {selected_key}")


if __name__ == "__main__":
    main()

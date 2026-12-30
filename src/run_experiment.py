"""QEvasion 回答清晰度三分类与 QNLI 跨任务迁移。"""

from __future__ import annotations

import json
import os
import random
import re
import sys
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
from sklearn.metrics import (accuracy_score, confusion_matrix,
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
        "group": df[CONFIG["source_dev_group"]].fillna("").astype(str),
        "president": df["president"].fillna("").astype(str),
        "evasion_label": df["evasion_label"].fillna("").astype(str),
        "source_index": df["index"],
    })


def adapt_qnli(ds) -> pd.DataFrame:
    """保留问题，将第二段换成证据句。0 表示含答案，1 表示不含答案。"""
    df = ds.to_pandas()
    if not df["label"].isin([0, 1]).all():
        raise ValueError("QNLI 只使用有标注的训练集和验证集")
    return pd.DataFrame({
        "text_a": df["question"].fillna("").astype(str),
        "text_b": df["sentence"].fillna("").astype(str),
        "label": np.array(QNLI_CLASSES, dtype=object)[df["label"].to_numpy(dtype=int)],
        "group": "",
        "source_index": df["idx"],
    })


def qnli_pool(train):
    """迁移和小样本对照共用完全相同的 5,000 条训练样本。"""
    chosen, _ = train_test_split(
        np.arange(len(train)), train_size=CONFIG["qnli_train_sample"],
        stratify=train.label, random_state=SEED,
    )
    return train.iloc[chosen].reset_index(drop=True)


def source_split(train):
    # 留出 20% 的访谈标题，同一访谈的追问不会分散到拟合集和开发集。
    split = GroupShuffleSplit(n_splits=1, test_size=CONFIG["source_dev_fraction"], random_state=SEED)
    fit, dev = next(split.split(train, groups=train.group))
    assert set(train.iloc[fit].group).isdisjoint(train.iloc[dev].group)
    return fit, dev


def joined(df: pd.DataFrame) -> list[str]:
    return (df.text_a + CONFIG["text_separator"] + df.text_b).tolist()


def evaluate(y_true, y_pred, labels) -> dict:
    p, r, f, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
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


def classifier(weight):
    # scikit-learn 1.10 用 alpha 表示正则强度，对应实验设置中的 1/C。
    return LogisticRegression(alpha=1.0 / CONFIG["lr_c"], class_weight=weight,
                              max_iter=CONFIG["lr_max_iter"], random_state=SEED)


def tfidf_pipeline(ngram_range, class_weight):
    """每次拟合时只从当前训练子集建立词表并计算 IDF。"""
    return Pipeline([
        ("vectorizer", TfidfVectorizer(ngram_range=ngram_range, max_features=CONFIG["tfidf_max_features"],
                                       min_df=CONFIG["tfidf_min_df"], sublinear_tf=True, lowercase=True)),
        ("classifier", classifier(class_weight)),
    ])


def pair_features(a, b):
    """保留问题和回答的顺序，并用绝对差、逐元素乘积表示两段文字的关系。"""
    return np.concatenate([a, b, np.abs(a - b), a * b], axis=1)


def embedding_features(model, frames: list[pd.DataFrame]):
    # 编码器冻结。同一段文字只编码一次，各数据集仍按各自的原顺序取向量。
    all_texts = list(dict.fromkeys(
        text for df in frames for column in (df.text_a, df.text_b) for text in column
    ))
    log(f"Encoding {len(all_texts)} unique texts with {CONFIG['encoder']}")
    vectors = model.encode(all_texts, batch_size=CONFIG["encoder_batch_size"],
                           show_progress_bar=False, normalize_embeddings=True,
                           convert_to_numpy=True)
    lookup = {text: vectors[i] for i, text in enumerate(all_texts)}
    output = []
    for df in frames:
        a = np.stack([lookup[t] for t in df.text_a]).astype(np.float32)
        b = np.stack([lookup[t] for t in df.text_b]).astype(np.float32)
        output.append(pair_features(a, b))
    return output


def error_analysis(df, pred):
    out = df.copy()
    out["prediction"] = pred
    out["correct"] = out.label == out.prediction
    out["answer_words"] = out.text_b.map(words)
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
    # 公开结果仅保留原始索引和分类信息，访谈原文按数据集链接查阅。
    examples = [{"source_index": int(r.source_index), "gold": r.label,
                 "prediction": r.prediction, "answer_words": int(r.answer_words)}
                for r in chosen]
    return {"examples": examples, "total_errors": len(errors)}


def fit_stats(model):
    """记录逻辑回归实际使用的维度和迭代次数，便于区分训练上限与实际用量。"""
    if isinstance(model, Pipeline):
        model = model.named_steps["classifier"]
    return {"n_features": int(model.n_features_in_), "n_iter": int(model.n_iter_.max())}


def method_examples(test, qval, xtest, xval, tfidf, embedding_clf):
    """第 3 章的例子仅用于解释最终预测，不参与选择模型。"""
    def locate(df, index):
        row, = np.flatnonzero(df.source_index == index)
        return int(row)

    def probabilities(model, features):
        return dict(zip(model.classes_, model.predict_proba(features)[0].astype(float).tolist()))

    # 句对向量的最后四分之一为两个单位向量的逐维乘积，求和即余弦相似度。
    def cosine(features, row):
        return float(features[row, -features.shape[1] // 4:].sum())

    i = locate(test, 147)
    vectorizer = tfidf.named_steps["vectorizer"]
    j = vectorizer.vocabulary_["already have"]
    text = joined(test.iloc[[i]])
    return {
        "qe_test_147": {
            "tfidf_probabilities": probabilities(tfidf, text),
            "minilm_probabilities": probabilities(embedding_clf, xtest[[i]]),
            "cosine": cosine(xtest, i),
            "already_have_idf": float(vectorizer.idf_[j]),
            "already_have_weight": float(vectorizer.transform(text)[0, j]),
        },
        "qnli_5_before_mapping": probabilities(tfidf, joined(qval.iloc[[locate(qval, 5)]])),
        "qnli_cosine": {str(k): cosine(xval, locate(qval, k)) for k in (125, 3986)},
    }


def main():
    ROOT.mkdir(exist_ok=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(CONFIG["torch_threads"])
    log(f"Python {sys.version.split()[0]}, torch {torch.__version__}, sklearn {sklearn.__version__}; seed={SEED}")

    qe = read_dataset("QEvasion")
    qnli = read_dataset("QNLI")
    train, test = adapt_qe(qe["train"]), adapt_qe(qe["test"])
    qtrain = qnli_pool(adapt_qnli(qnli["train"]))
    qval = adapt_qnli(qnli["validation"])
    audit_data = audit(qe["train"], qe["test"], train, test, qtrain, qval)
    save_json("data_audit.json", audit_data)
    log(f"QEvasion train={len(train)}, test={len(test)}; QNLI sampled train={len(qtrain)}, validation={len(qval)}")
    log(f"QEvasion test/train title overlap={audit_data['qe_title_overlap_train_test']} (None means test metadata absent)")

    fit_idx, dev_idx = source_split(train)
    fit, dev = train.iloc[fit_idx], train.iloc[dev_idx]
    split_info = {
        "fit": len(fit), "dev": len(dev), "group": CONFIG["source_dev_group"], "seed": SEED,
        "fit_titles": fit.group.nunique(), "dev_titles": dev.group.nunique(),
        "fit_labels": dict(Counter(fit.label)), "dev_labels": dict(Counter(dev.label)),
    }
    # 两种表示共用这一次划分，只按开发集 Macro-F1 选参，选定后用整个训练集再拟合。
    source_results = {}
    best_tfidf = None
    best_tfidf_score = -1.0
    for ngram in [(1, 1), (1, 2)]:
        for weight in [None, "balanced"]:
            key = f"tfidf_{ngram[1]}gram_{weight or 'none'}"
            pipe = tfidf_pipeline(ngram, weight)
            pipe.fit(joined(fit), fit.label)
            m = evaluate(dev.label, pipe.predict(joined(dev)), CLASSES)
            source_results[key] = {
                "dev": m, "config": {"ngram_range": ngram, "class_weight": weight},
                "dev_fit": fit_stats(pipe),
            }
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
        clf = classifier(weight)
        clf.fit(xtrain[fit_idx], fit.label)
        m = evaluate(dev.label, clf.predict(xtrain[dev_idx]), CLASSES)
        source_results[key] = {
            "dev": m, "config": {"class_weight": weight, "feature_dim": int(xtrain.shape[1])},
            "dev_fit": fit_stats(clf),
        }
        log(f"{key} dev macro-F1={m['macro_f1']:.4f}")
        if m["macro_f1"] > best_embedding_score:
            best_embedding_score, best_embedding = m["macro_f1"], (weight, key)
    embedding_clf = classifier(best_embedding[0])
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
    # 先在三个源类别中选出预测标签，再映射成两类。提前相加概率会改变决策。
    to_qnli = CONFIG["direct_transfer_mapping"]
    direct_tfidf = np.array([to_qnli[p] for p in tfidf.predict(joined(qval))])
    direct_emb = np.array([to_qnli[p] for p in embedding_clf.predict(xqval)])
    transfer_results["tfidf_direct"] = evaluate(q_gold, direct_tfidf, QNLI_CLASSES)
    transfer_results["minilm_direct"] = evaluate(q_gold, direct_emb, QNLI_CLASSES)
    log(f"Direct QNLI macro-F1 TF-IDF={transfer_results['tfidf_direct']['macro_f1']:.4f}, encoder={transfer_results['minilm_direct']['macro_f1']:.4f}")

    # TF-IDF 重建目标词表和分类器。MiniLM 沿用冻结编码器，只重训二分类器。
    q_tfidf = tfidf_pipeline(best_tfidf[0], best_tfidf[1])
    q_tfidf.fit(joined(qtrain), qtrain.label)
    q_tf_pred = q_tfidf.predict(joined(qval))
    transfer_results["tfidf_adapted"] = evaluate(q_gold, q_tf_pred, QNLI_CLASSES)
    q_embedding = classifier(best_embedding[0])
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

    metrics = {
        "source_dev_split": split_info,
        "source": source_results,
        "selected_by_dev": selected_key,
        "transfer": transfer_results,
        "training": {
            "tfidf_source": fit_stats(tfidf), "minilm_source": fit_stats(embedding_clf),
            "tfidf_adapted": fit_stats(q_tfidf), "minilm_adapted": fit_stats(q_embedding),
        },
        "examples": method_examples(test, qval, xtest, xqval, tfidf, embedding_clf),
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
    log(f"Source classifier selected by dev: {selected_key}")


if __name__ == "__main__":
    main()

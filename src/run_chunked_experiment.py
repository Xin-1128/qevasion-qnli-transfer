"""MiniLM 全文分段对照。每段保留 254 个正文子词，等权平均后归一化。"""

import json
import random
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit

import run_experiment as base
from data_io import OUTPUT, read_dataset


OUT = OUTPUT / "chunked"
CONFIG = {
    **base.CONFIG, "answer_chunk_content_tokens": 254, "answer_chunk_overlap": 0,
    "answer_pooling": "equal mean of L2-normalized chunk embeddings, then L2 normalize",
    "class_weight": "balanced", "C": 1.0, "encoder_frozen": True, "max_answer_chunks": None,
}


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def features(encoder, frames):
    tokenizer = encoder.tokenizer
    special = tokenizer.num_special_tokens_to_add(pair=False)
    assert special == 2 and special + CONFIG["answer_chunk_content_tokens"] == 256
    questions = list(dict.fromkeys(t for df in frames for t in df.text_a))
    qvec = encoder.encode(questions, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    qlookup = dict(zip(questions, qvec))
    answers = list(dict.fromkeys(t for df in frames for t in df.text_b))
    encoded, owners, counts, lengths = [], [], [], []
    for owner, s in enumerate(answers):
        ids = tokenizer(s, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
        # 256 个位置中为 [CLS] 和 [SEP] 各留一个。拼回原序列可检查漏切或重复。
        chunks = [ids[i:i+254] for i in range(0, len(ids), 254)] or [[]]
        assert [v for ch in chunks for v in ch] == ids
        counts.append(len(chunks))
        lengths.append(len(ids))
        for ch in chunks:
            ids2 = [tokenizer.cls_token_id] + ch + [tokenizer.sep_token_id]
            assert len(ids2) <= 256
            encoded.append({"input_ids": ids2, "attention_mask": [1] * len(ids2),
                            "token_type_ids": [0] * len(ids2)})
            owners.append(owner)

    # 按长度排序以减少填充。向量写回原索引，再按原始顺序求和。
    order = np.argsort([-len(x["input_ids"]) for x in encoded], kind="stable")
    vectors = np.empty((len(encoded), 384), np.float32)
    encoder.eval()
    with torch.inference_mode():
        for start in range(0, len(order), 64):
            batch = order[start:start+64]
            inputs = tokenizer.pad([encoded[i] for i in batch], padding=True, return_tensors="pt")
            embedding = encoder(dict(inputs))["sentence_embedding"]
            vectors[batch] = torch.nn.functional.normalize(embedding, p=2, dim=1).cpu().numpy()

    pooled = np.zeros((len(answers), 384), np.float32)
    for i, owner in enumerate(owners):
        pooled[owner] += vectors[i]
    pooled /= np.array(counts, dtype=np.float32)[:, None]
    pooled /= np.maximum(np.linalg.norm(pooled, axis=-1, keepdims=True), 1e-12)
    alookup = dict(zip(answers, pooled))

    # 短回答只占一段，两种编码方式得到的向量应在浮点误差范围内一致。
    check = [i for i, c in enumerate(counts) if c == 1][:16]
    direct = encoder.encode([answers[i] for i in check], normalize_embeddings=True, show_progress_bar=False)
    delta = float(np.max(np.abs(direct - pooled[check])))
    assert delta < 2e-5, delta
    output = []
    for df in frames:
        q = np.stack([qlookup[t] for t in df.text_a])
        a = np.stack([alookup[t] for t in df.text_b])
        output.append(np.concatenate([q, a, np.abs(q-a), q*a], axis=1).astype(np.float32))

    index = {a: i for i, a in enumerate(answers)}
    stats = {
        "unique_answers": len(answers), "total_chunks": len(encoded), "content_tokens": 254,
        "special_tokens": special, "max_chunks": max(counts), "all_tokens_covered": True,
        "single_chunk_max_abs_diff": delta,
        "answer_rows": {name: {
            "n": len(df), "over_254_tokens": sum(lengths[index[t]] > 254 for t in df.text_b),
            "total_chunks": sum(counts[index[t]] for t in df.text_b),
        } for name, df in zip(["train", "test"], frames)},
    }
    return output, stats


def classifier():
    return LogisticRegression(C=1, class_weight="balanced", max_iter=1500, random_state=base.SEED)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.time()
    random.seed(base.SEED)
    np.random.seed(base.SEED)
    torch.manual_seed(base.SEED)
    torch.set_num_threads(8)
    qe = read_dataset("QEvasion")
    train, test = base.adapt_qe(qe["train"]), base.adapt_qe(qe["test"])
    split = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=base.SEED)
    fit, dev = next(split.split(train, groups=train.group))
    assert len(fit) == 3182 and len(dev) == 266
    assert not (set(train.iloc[fit].group) & set(train.iloc[dev].group))
    encoder = SentenceTransformer(CONFIG["encoder"], device="cpu", revision=CONFIG["encoder_revision"])
    encoder.max_seq_length = 256
    for param in encoder.parameters():
        param.requires_grad_(False)
    (xtrain, xtest), stats = features(encoder, [train, test])
    save("chunk_audit.json", stats)
    trial = classifier().fit(xtrain[fit], train.iloc[fit].label)
    validation = base.evaluate(train.iloc[dev].label, trial.predict(xtrain[dev]), base.CLASSES)
    pred = classifier().fit(xtrain, train.label).predict(xtest)
    scores = base.evaluate(test.label, pred, base.CLASSES)
    save("metrics.json", {"dev": validation, "test": scores, "feature_dim": 1536,
                         "elapsed_seconds": time.time() - start, "reuse_cache": False, "config": CONFIG})
    rows = test[["source_index", "label"]].rename(columns={"label": "gold"}).copy()
    rows["prediction"] = pred
    rows.to_csv(OUT / "predictions_qe_test.csv", index=False, encoding="utf-8-sig")
    print(f"Chunked MiniLM: chunks={stats['total_chunks']}, Macro-F1={scores['macro_f1']:.6f}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python


from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, f1_score,
    matthews_corrcoef, precision_recall_fscore_support, roc_auc_score,
)

BASE = {"A": 0, "C": 1, "G": 2, "T": 3}
K = 4


def kmer_freq(seq: str) -> np.ndarray:
    """4-mer 频率向量（256 维）"""
    freq = np.zeros(4 ** K, dtype=np.float32)
    for i in range(len(seq) - K + 1):
        idx = 0
        for j in range(K):
            idx = idx * 4 + BASE[seq[i + j]]
        freq[idx] += 1
    return freq / (len(seq) - K + 1)


def read_jsonl(path: str | Path):
    seqs, labels = [], []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            seqs.append(r["sequence"])
            labels.append(r["label"])
    return seqs, labels


def _metrics(y_true, y_pred, probs, num_classes):
    mcc = float(matthews_corrcoef(y_true, y_pred))
    if num_classes == 2:
        p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
        return {
            "mcc": mcc,
            "precision": float(p), "recall": float(r), "f1": float(f1),
            "auroc": float(roc_auc_score(y_true, probs[:, 1])),
            "auprc": float(average_precision_score(y_true, probs[:, 1])),
        }
    return {
        "mcc": mcc,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--max-iter", type=int, default=1000)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)

    train_seqs, train_labels = read_jsonl(data_dir / "train.jsonl")
    val_seqs, val_labels = read_jsonl(data_dir / "val.jsonl")
    test_seqs, test_labels = read_jsonl(data_dir / "test.jsonl")

    unique_labels = sorted(set(train_labels))
    num_classes = len(unique_labels)
    print(f"[kmer] labels={unique_labels} train={len(train_seqs)} val={len(val_seqs)} test={len(test_seqs)}")

    X_train = np.vstack([kmer_freq(s) for s in train_seqs])
    X_val = np.vstack([kmer_freq(s) for s in val_seqs])
    X_test = np.vstack([kmer_freq(s) for s in test_seqs])

    clf = LogisticRegression(C=args.C, max_iter=args.max_iter, random_state=13)
    clf.fit(X_train, train_labels)

    val_pred = clf.predict(X_val)
    val_proba = clf.predict_proba(X_val)
    test_pred = clf.predict(X_test)
    test_proba = clf.predict_proba(X_test)

    # 用 val 选最佳 C（轻量：C in {0.01,0.1,1,10}）
    best_C, best_val = args.C, -1.0
    monitor = "macro_f1" if num_classes > 2 else "mcc"
    for c in [0.01, 0.1, 1.0, 10.0]:
        m = LogisticRegression(C=c, max_iter=args.max_iter, random_state=13)
        m.fit(X_train, train_labels)
        vp = m.predict(X_val)
        vpr = m.predict_proba(X_val)
        mm = _metrics(np.array([unique_labels.index(l) for l in val_labels]),
                      np.array([unique_labels.index(l) for l in vp]), vpr, num_classes)
        if mm[monitor] > best_val:
            best_val, best_C = mm[monitor], c
    print(f"[kmer] 用 val 选 C：best_C={best_C} best_val_{monitor}={best_val:.4f}")

    clf = LogisticRegression(C=best_C, max_iter=args.max_iter, random_state=13)
    clf.fit(X_train, train_labels)
    test_pred = clf.predict(X_test)
    test_proba = clf.predict_proba(X_test)

    y_true = np.array([unique_labels.index(l) for l in test_labels])
    y_pred = np.array([unique_labels.index(l) for l in test_pred])
    test_m = _metrics(y_true, y_pred, test_proba, num_classes)

    result = {
        "model_name": "k-mer-baseline",
        "k": K,
        "task": data_dir.name,
        "eval_axis": data_dir.parent.name,
        "best_C": best_C,
        f"best_val_{monitor}": best_val,
        "test_metrics": test_m,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[kmer] 测试结果: {test_m}")
    print(f"[kmer] 结果写入 {args.output}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
#计算测试样本与训练集最近窗口的序列 identity，并按 identity 分层统计性能。


from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

BASE = {"A": 0, "C": 1, "G": 2, "T": 3}


def _read_jsonl(path: str | Path) -> list[dict]:
    records = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _encode(seq: str) -> np.ndarray:
    return np.array([BASE[c] for c in seq], dtype=np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-jsonl", required=True)
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--window-size", type=int, default=512)
    parser.add_argument("--bins", default="0,0.95,0.98,0.99,0.995,1.0001",
                        help="identity 分档上界，逗号分隔")
    args = parser.parse_args()

    bins = [float(x) for x in args.bins.split(",")]
    bin_labels = [f"[{bins[i]:.3f},{bins[i+1]:.3f})" for i in range(len(bins) - 1)]
    bin_labels[-1] = f"[{bins[-2]:.3f},{bins[-1] - 0.0001:.3f}]"

    print("[sim] 读取训练集 ...")
    train_records = _read_jsonl(args.train_jsonl)
    train_mat = np.stack([_encode(r["sequence"]) for r in train_records])
    print(f"[sim] 训练窗口数: {train_mat.shape[0]}")

    print("[sim] 读取测试集 ...")
    test_records = _read_jsonl(args.test_jsonl)
    print(f"[sim] 测试样本数: {len(test_records)}")

    print("[sim] 读取逐样本预测 ...")
    pred_by_id = {}
    for line in Path(args.predictions).open("r", encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        pred_by_id[d["sample_id"]] = d["predicted"]

    print("[sim] 计算最近训练窗口的 sequence identity ...")
    # 按 identity 分档统计
    stats = {label: {"n": 0, "correct": 0, "n_pos": 0, "correct_pos": 0,
                     "n_neg": 0, "correct_neg": 0} for label in bin_labels}

    per_sample = []
    for i, r in enumerate(test_records):
        pred = pred_by_id.get(r["sample_id"])
        if pred is None:
            continue
        t = _encode(r["sequence"])
        dist = (train_mat != t).sum(axis=1)
        identity = 1.0 - int(dist.min()) / args.window_size
        bin_idx = min(np.searchsorted(bins, identity, side="right") - 1, len(bin_labels) - 1)
        label = bin_labels[bin_idx]
        s = stats[label]
        s["n"] += 1
        is_correct = int(pred == r["label"])
        s["correct"] += is_correct
        if r["label"] == "positive":
            s["n_pos"] += 1
            s["correct_pos"] += is_correct
        else:
            s["n_neg"] += 1
            s["correct_neg"] += is_correct
        per_sample.append({
            "sample_id": r["sample_id"],
            "label": r["label"],
            "predicted": pred,
            "identity": round(identity, 6),
            "bin": label,
        })
        if (i + 1) % 500 == 0:
            print(f"[sim] 已处理 {i + 1}/{len(test_records)}")

    # 写 CSV
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["identity_bin", "n_total", "accuracy", "n_positive", "positive_recall",
                    "n_negative", "negative_specificity"])
        for label in bin_labels:
            s = stats[label]
            acc = s["correct"] / s["n"] if s["n"] else ""
            recall = s["correct_pos"] / s["n_pos"] if s["n_pos"] else ""
            spec = s["correct_neg"] / s["n_neg"] if s["n_neg"] else ""
            w.writerow([label, s["n"], acc, s["n_pos"], recall, s["n_neg"], spec])
            print(f"[sim] {label}: n={s['n']} acc={acc} "
                  f"pos_recall={recall} neg_spec={spec}")

    # 附：逐样本 identity 明细
    per_sample_path = out_path.with_suffix(".per_sample.csv")
    with per_sample_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "label", "predicted", "identity", "bin"])
        for d in per_sample:
            w.writerow([d["sample_id"], d["label"], d["predicted"], d["identity"], d["bin"]])

    print(f"[sim] 分层结果: {out_path}")
    print(f"[sim] 逐样本明细: {per_sample_path}")


if __name__ == "__main__":
    main()

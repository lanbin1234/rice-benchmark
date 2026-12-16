#!/usr/bin/env python
#构建 ZH11 的 motif-matched 负样本测试集


from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from rice_benchmark.dataset import (
    NEGATIVE_GC_MATCHED,
    NEGATIVE_PSEUDO,
    NEGATIVE_STANDARD,
    export_negative_site_samples,
    export_positive_site_samples,
    write_jsonl,
)
from rice_benchmark.fasta import load_fasta
from rice_benchmark.gff3 import build_transcript_models, parse_gff3

BINARY_TASKS = ["splice_donor", "splice_acceptor", "translation_start", "translation_stop"]


def _sample(records, n: int, seed: int, offset: int = 0):
    """随机采样 n 条记录（不足则全取），offset 用于让各类型采样种子不同。"""
    rng = random.Random(seed + offset)
    if len(records) <= n:
        return list(records)
    return rng.sample(records, n)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fasta", required=True)
    parser.add_argument("--gff3", required=True)
    parser.add_argument("--task", required=True, choices=BINARY_TASKS)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cultivar", default="ZH11")
    parser.add_argument("--window-size", type=int, default=512)
    parser.add_argument("--min-anchor-distance", type=int, default=512)
    parser.add_argument("--hard-near-distance", type=int, default=1024)
    parser.add_argument("--standard-stride", type=int, default=512)
    parser.add_argument("--per-transcript-cap", type=int, default=256)
    parser.add_argument("--gc-matched-per-transcript-cap", type=int, default=64)
    parser.add_argument("--target-per-class", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    task = args.task
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[build] 加载 ZH11 FASTA: {args.fasta}")
    sequences = load_fasta(args.fasta)
    print(f"[build] 加载 ZH11 GFF3: {args.gff3}")
    features = parse_gff3(args.gff3)
    transcripts = build_transcript_models(features)
    print(f"[build] 解析到 {len(transcripts)} 个转录本")

    # ZH11 整个基因组是 cross-cultivar 的测试集，因此 split_override="test"
    split_override = "test"

    print("[build] 导出正样本 ...")
    positives = export_positive_site_samples(
        task_name=task,
        transcripts=transcripts,
        sequences=sequences,
        window_size=args.window_size,
        cultivar=args.cultivar,
        eval_axis="cultivar_held_out",
        manifest_by_seqid=None,
        split_override=split_override,
    )
    print(f"[build] 正样本候选: {len(positives)}")

    print("[build] 导出负样本（standard / pseudo / gc_matched）...")
    negatives = export_negative_site_samples(
        task_name=task,
        transcripts=transcripts,
        sequences=sequences,
        positives=positives,
        window_size=args.window_size,
        cultivar=args.cultivar,
        eval_axis="cultivar_held_out",
        manifest_by_seqid=None,
        split_override=split_override,
        standard_stride=args.standard_stride,
        min_anchor_distance=args.min_anchor_distance,
        hard_near_distance=args.hard_near_distance,
        per_transcript_cap=args.per_transcript_cap,
        gc_matched_per_transcript_cap=args.gc_matched_per_transcript_cap,
        seed=args.seed,
    )

    neg_by_tag = {
        NEGATIVE_STANDARD: [s for s in negatives if s.subset_tag == NEGATIVE_STANDARD],
        NEGATIVE_PSEUDO: [s for s in negatives if s.subset_tag == NEGATIVE_PSEUDO],
        NEGATIVE_GC_MATCHED: [s for s in negatives if s.subset_tag == NEGATIVE_GC_MATCHED],
    }
    for tag, recs in neg_by_tag.items():
        print(f"[build] 负样本候选 {tag}: {len(recs)}")

    # 采样：正样本 target_per_class 个；每种负样本 target_per_class 个
    sel_pos = _sample(positives, args.target_per_class, args.seed, offset=0)
    sel_by_tag = {
        tag: _sample(recs, args.target_per_class, args.seed, offset=i + 1)
        for i, (tag, recs) in enumerate(neg_by_tag.items())
    }

    stats = {
        "task": task,
        "cultivar": args.cultivar,
        "window_size": args.window_size,
        "min_anchor_distance": args.min_anchor_distance,
        "hard_near_distance": args.hard_near_distance,
        "standard_stride": args.standard_stride,
        "seed": args.seed,
        "target_per_class": args.target_per_class,
        "subset_counts": {
            "positive": len(sel_pos),
            NEGATIVE_STANDARD: len(sel_by_tag[NEGATIVE_STANDARD]),
            NEGATIVE_PSEUDO: len(sel_by_tag[NEGATIVE_PSEUDO]),
            NEGATIVE_GC_MATCHED: len(sel_by_tag[NEGATIVE_GC_MATCHED]),
        },
    }

    # 三个测试子集：相同正样本 + 一种负样本
    subset_files = {
        "test_standard.jsonl": sel_by_tag[NEGATIVE_STANDARD],
        "test_pseudo.jsonl": sel_by_tag[NEGATIVE_PSEUDO],
        "test_gc_matched.jsonl": sel_by_tag[NEGATIVE_GC_MATCHED],
    }
    for fname, neg_recs in subset_files.items():
        combined = list(sel_pos) + list(neg_recs)
        rng = random.Random(args.seed)
        rng.shuffle(combined)
        write_jsonl(out_dir / fname, combined)
        print(f"[build] 写出 {fname}: {len(combined)} 样本（正 {len(sel_pos)} + 负 {len(neg_recs)}）")

    (out_dir / "build_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[build] 完成，输出目录: {out_dir}")


if __name__ == "__main__":
    main()

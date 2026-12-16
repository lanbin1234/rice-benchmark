#!/usr/bin/env python
# 用 cross-cultivar checkpoint 对 ZH11 的三种负样本测试子集推理并报告指标。


from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from rice_benchmark.manual_runner import (
    SequenceClassifierWithMLP,
    _load_backbone,
    _resolve_backbone_hidden_size,
)
from rice_benchmark.model_registry import get_model_spec


def _read_jsonl(path: str | Path) -> list[dict]:
    records = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _metrics(y_true, y_pred, probs_positive):
    from sklearn.metrics import (
        average_precision_score,
        f1_score,
        matthews_corrcoef,
        precision_recall_fscore_support,
        roc_auc_score,
    )

    mcc = float(matthews_corrcoef(y_true, y_pred))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    return {
        "mcc": mcc,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "auroc": float(roc_auc_score(y_true, probs_positive)),
        "auprc": float(average_precision_score(y_true, probs_positive)),
        "sample_count": len(y_true),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-summary", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default=None)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    summary = json.loads(Path(args.run_summary).read_text(encoding="utf-8"))
    model_name = summary["model_name"]
    model_ref = summary["model_ref"]
    tokenizer_ref = summary["tokenizer_ref"]
    precision = args.precision or summary.get("precision", "bf16")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if precision == "bf16":
        autocast_dtype = torch.bfloat16
    elif precision == "fp16":
        autocast_dtype = torch.float16
    else:
        autocast_dtype = None

    print(f"[eval] model={model_name} ref={model_ref} device={device} precision={precision}")

    spec = get_model_spec(model_name)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_ref, trust_remote_code=spec.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token

    backbone = _load_backbone(model_name, model_ref, spec)
    hidden_size = _resolve_backbone_hidden_size(backbone)

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    id_to_label = ckpt["id_to_label"]  # {id: label}
    label_to_id = {label: i for i, label in id_to_label.items()}
    num_labels = len(id_to_label)

    head_cfg = (ckpt.get("run_config") or {}).get("classifier_head") or {}
    model = SequenceClassifierWithMLP(
        backbone=backbone,
        input_hidden_size=hidden_size,
        mlp_hidden_size=int(head_cfg.get("hidden_size", 512)),
        num_hidden_layers=int(head_cfg.get("num_hidden_layers", 1)),
        activation_name=str(head_cfg.get("activation", "GELU")),
        num_labels=num_labels,
        dropout=float(head_cfg.get("dropout", 0.1)),
        supports_attention_mask=model_name != "PlantCAD2",
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    def predict(records: list[dict]):
        seqs = [r["sequence"] for r in records]
        labels = [label_to_id[r["label"]] for r in records]
        logits_list = []
        with torch.no_grad():
            for i in range(0, len(seqs), args.batch_size):
                batch = seqs[i : i + args.batch_size]
                encoded = tokenizer(batch, padding=True, truncation=True, return_tensors="pt")
                inputs = {k: v.to(device) for k, v in encoded.items() if k != "token_type_ids"}
                if not model.supports_attention_mask:
                    inputs.pop("attention_mask", None)
                with torch.autocast(
                    device_type=device.type, dtype=autocast_dtype,
                    enabled=autocast_dtype is not None and device.type == "cuda",
                ):
                    logits = model(**inputs)
                logits_list.append(logits.float().cpu())
        logits = torch.cat(logits_list, dim=0)
        probs = logits.softmax(dim=-1)
        pred = logits.argmax(dim=-1)
        return labels, pred.tolist(), probs.tolist()

    positive_id = label_to_id.get("positive")
    result = {}
    subset_files = {
        "conventional": "test_standard.jsonl",
        "pseudo": "test_pseudo.jsonl",
        "gc_matched": "test_gc_matched.jsonl",
    }
    for subset_name, fname in subset_files.items():
        path = Path(args.test_dir) / fname
        if not path.exists():
            print(f"[eval] 跳过（不存在）: {path}")
            continue
        records = _read_jsonl(path)
        labels, pred, probs = predict(records)
        # 二分类：正类概率取 positive 列
        pos_probs = [p[positive_id] if positive_id is not None else p[1] for p in probs]
        m = _metrics(labels, pred, pos_probs)
        result[subset_name] = m
        print(f"[eval] {subset_name}: MCC={m['mcc']:.4f} F1={m['f1']:.4f} "
              f"AUROC={m['auroc']:.4f} AUPRC={m['auprc']:.4f} n={m['sample_count']}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[eval] 结果写入: {args.output}")


if __name__ == "__main__":
    main()

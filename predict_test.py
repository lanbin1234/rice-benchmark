#!/usr/bin/env python
#用 checkpoint 对测试集逐样本推理，输出每个样本的预测（供 similarity_stratify.py 分层）。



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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-summary", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test-jsonl", required=True)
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

    print(f"[predict] model={model_name} device={device}")

    spec = get_model_spec(model_name)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_ref, trust_remote_code=spec.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token

    backbone = _load_backbone(model_name, model_ref, spec)
    hidden_size = _resolve_backbone_hidden_size(backbone)

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    id_to_label = ckpt["id_to_label"]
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

    records = _read_jsonl(args.test_jsonl)
    print(f"[predict] 测试样本数: {len(records)}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fout:
        with torch.no_grad():
            for i in range(0, len(records), args.batch_size):
                batch = records[i : i + args.batch_size]
                seqs = [r["sequence"] for r in batch]
                encoded = tokenizer(seqs, padding=True, truncation=True, return_tensors="pt")
                inputs = {k: v.to(device) for k, v in encoded.items() if k != "token_type_ids"}
                if not model.supports_attention_mask:
                    inputs.pop("attention_mask", None)
                with torch.autocast(
                    device_type=device.type, dtype=autocast_dtype,
                    enabled=autocast_dtype is not None and device.type == "cuda",
                ):
                    logits = model(**inputs)
                probs = logits.float().softmax(dim=-1).cpu().numpy()
                preds = logits.argmax(dim=-1).cpu().tolist()
                for r, pred_id, prob_row in zip(batch, preds, probs):
                    out = {
                        "sample_id": r["sample_id"],
                        "label": r["label"],
                        "predicted": id_to_label[pred_id],
                        "probs": {id_to_label[j]: float(prob_row[j]) for j in range(num_labels)},
                    }
                    fout.write(json.dumps(out, ensure_ascii=False) + "\n")

    print(f"[predict] 结果写入: {out_path}")


if __name__ == "__main__":
    main()

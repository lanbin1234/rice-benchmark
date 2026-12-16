#!/usr/bin/env python


from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

BASE = {"A": 0, "C": 1, "G": 2, "T": 3}


def onehot(seq: str) -> np.ndarray:
    """序列 -> one-hot (4, L) float32"""
    m = np.zeros((4, len(seq)), dtype=np.float32)
    for i, c in enumerate(seq):
        m[BASE[c], i] = 1.0
    return m


class JsonlDataset(Dataset):
    def __init__(self, path: str, label_to_id: dict[str, int]):
        self.records = []
        with Path(path).open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.records.append(json.loads(line))
        self.label_to_id = label_to_id

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        return (
            torch.from_numpy(onehot(r["sequence"])),
            torch.tensor(self.label_to_id[r["label"]], dtype=torch.long),
        )


class CNNBaseline(nn.Module):
    """空洞卷积 CNN，感受野 ≈ 512 bp，约 210 万参数。"""

    def __init__(self, num_classes: int, dropout: float = 0.3):
        super().__init__()

        def block(cin, cout, dilation, pool):
            layers = [
                nn.Conv1d(cin, cout, kernel_size=8, dilation=dilation,
                          padding=dilation * 7 // 2),
                nn.BatchNorm1d(cout),
                nn.ReLU(inplace=True),
            ]
            if pool:
                layers.append(nn.MaxPool1d(4))
            return nn.Sequential(*layers)

        self.block1 = block(4, 256, dilation=1, pool=True)   # (256, 128)
        self.block2 = block(256, 256, dilation=2, pool=True)  # (256, 32)
        self.block3 = block(256, 512, dilation=4, pool=False)  # (512, 32)

        self.fc = nn.Sequential(
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x_max = x.max(dim=-1).values
        x_avg = x.mean(dim=-1)
        x = torch.cat([x_max, x_avg], dim=-1)  # (B, 1024)
        return self.fc(x)


def _metrics(y_true, y_pred, probs, num_classes):
    from sklearn.metrics import (
        average_precision_score, balanced_accuracy_score, f1_score,
        matthews_corrcoef, precision_recall_fscore_support, roc_auc_score,
    )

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


def evaluate(model, loader, device, num_classes):
    model.eval()
    ys, preds, prob_list = [], [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device))
            probs = logits.softmax(dim=-1).cpu().numpy()
            preds.extend(logits.argmax(dim=-1).cpu().tolist())
            ys.extend(y.tolist())
            prob_list.append(probs)
    return _metrics(np.array(ys), np.array(preds), np.concatenate(prob_list), num_classes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    # 读标签空间（以 train 为准）
    data_dir = Path(args.data_dir)
    labels = []
    with (data_dir / "train.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                labels.append(json.loads(line)["label"])
    unique_labels = sorted(set(labels))
    label_to_id = {l: i for i, l in enumerate(unique_labels)}
    num_classes = len(unique_labels)

    train_ds = JsonlDataset(data_dir / "train.jsonl", label_to_id)
    val_ds = JsonlDataset(data_dir / "val.jsonl", label_to_id)
    test_ds = JsonlDataset(data_dir / "test.jsonl", label_to_id)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    print(f"[cnn] labels={unique_labels} device={device} "
          f"train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

    model = CNNBaseline(num_classes).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[cnn] 参数量 = {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    monitor = "macro_f1" if num_classes > 2 else "mcc"
    best_metric, best_epoch, stale = -1.0, 0, 0
    best_state = None

    for epoch in range(1, args.max_epochs + 1):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
        val_m = evaluate(model, val_loader, device, num_classes)
        cur = val_m[monitor]
        print(f"[cnn] epoch {epoch}: val_{monitor}={cur:.4f} val_mcc={val_m['mcc']:.4f}")
        if cur > best_metric:
            best_metric, best_epoch, stale = cur, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                break

    model.load_state_dict(best_state)
    test_m = evaluate(model, test_loader, device, num_classes)
    result = {
        "model_name": "CNN-baseline",
        "task": data_dir.name,
        "eval_axis": data_dir.parent.name,
        "num_parameters": n_params,
        "seed": args.seed,
        "best_epoch": best_epoch,
        f"best_val_{monitor}": best_metric,
        "test_metrics": test_m,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[cnn] 测试结果: {test_m}")
    print(f"[cnn] 结果写入 {args.output}")


if __name__ == "__main__":
    main()

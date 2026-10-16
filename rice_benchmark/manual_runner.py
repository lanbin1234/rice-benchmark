from __future__ import annotations

import argparse
from contextlib import nullcontext
import inspect
import json
import math
import os
import random
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    FullStateDictConfig,
    MixedPrecision,
    StateDictType,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from tqdm.auto import tqdm
from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

from .dataset import BINARY_HARD_NEGATIVE_TAGS, POSITIVE_LABEL
from .model_registry import get_model_spec


def _distributed_enabled() -> bool:
    return dist.is_available() and dist.is_initialized()


def _is_main_process() -> bool:
    return not _distributed_enabled() or dist.get_rank() == 0


def _print_event(payload: dict[str, Any]) -> None:
    if _is_main_process():
        print(json.dumps(payload, ensure_ascii=False), flush=True)


def _lazy_import_metrics():
    from sklearn.metrics import (
        average_precision_score,
        balanced_accuracy_score,
        f1_score,
        matthews_corrcoef,
        precision_recall_fscore_support,
        roc_auc_score,
    )

    return {
        "average_precision_score": average_precision_score,
        "balanced_accuracy_score": balanced_accuracy_score,
        "f1_score": f1_score,
        "matthews_corrcoef": matthews_corrcoef,
        "precision_recall_fscore_support": precision_recall_fscore_support,
        "roc_auc_score": roc_auc_score,
    }


def _extract_last_hidden_state(outputs: Any) -> torch.Tensor:
    hidden = getattr(outputs, "last_hidden_state", None)
    if hidden is not None:
        return hidden

    if isinstance(outputs, (tuple, list)) and outputs:
        hidden = outputs[0]
        if isinstance(hidden, (tuple, list)) and hidden:
            hidden = hidden[-1]
        if torch.is_tensor(hidden):
            return hidden

    raise TypeError(
        "Backbone output does not provide a usable last hidden state. "
        f"Received {type(outputs).__name__}."
    )


class JsonlSequenceDataset(Dataset):
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.records: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                self.records.append(json.loads(line))
        if not self.records:
            raise ValueError(f"No samples found in {self.path}.")

        unique_labels = sorted({record["label"] for record in self.records})
        self.label_to_id = {label: index for index, label in enumerate(unique_labels)}
        self.id_to_label = {index: label for label, index in self.label_to_id.items()}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        return {
            "sequence": record["sequence"],
            "label": self.label_to_id[record["label"]],
            "raw_label": record["label"],
            "metadata": {"_dataset_index": index, **record},
        }


class SequenceClassifierWithMLP(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        input_hidden_size: int,
        mlp_hidden_size: int,
        num_hidden_layers: int,
        activation_name: str,
        num_labels: int,
        dropout: float,
        supports_attention_mask: bool = True,
    ):
        super().__init__()
        self.backbone = backbone
        self.supports_attention_mask = supports_attention_mask
        forward_signature = inspect.signature(backbone.forward)
        self.backbone_accepts_var_kwargs = any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in forward_signature.parameters.values()
        )
        self.backbone_argument_names = set(forward_signature.parameters)
        self.classifier = self._build_classifier(
            input_hidden_size=input_hidden_size,
            mlp_hidden_size=mlp_hidden_size,
            num_hidden_layers=num_hidden_layers,
            activation_name=activation_name,
            num_labels=num_labels,
            dropout=dropout,
        )

    @staticmethod
    def _activation(activation_name: str) -> nn.Module:
        normalized = activation_name.strip().lower()
        if normalized == "gelu":
            return nn.GELU()
        if normalized == "relu":
            return nn.ReLU()
        if normalized == "silu":
            return nn.SiLU()
        raise ValueError(f"Unsupported MLP activation {activation_name!r}.")

    @classmethod
    def _build_classifier(
        cls,
        *,
        input_hidden_size: int,
        mlp_hidden_size: int,
        num_hidden_layers: int,
        activation_name: str,
        num_labels: int,
        dropout: float,
    ) -> nn.Sequential:
        if num_hidden_layers < 1:
            raise ValueError("num_hidden_layers must be at least 1 for the MLP classifier head.")

        layers: list[nn.Module] = []
        in_features = input_hidden_size
        for _ in range(num_hidden_layers):
            layers.append(nn.Linear(in_features, mlp_hidden_size))
            layers.append(cls._activation(activation_name))
            layers.append(nn.Dropout(dropout))
            in_features = mlp_hidden_size
        layers.append(nn.Linear(in_features, num_labels))
        return nn.Sequential(*layers)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **backbone_kwargs: torch.Tensor,
    ) -> torch.Tensor:
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        backbone_inputs = {
            "input_ids": input_ids,
            "output_hidden_states": False,
            "return_dict": True,
        }
        if self.supports_attention_mask:
            backbone_inputs["attention_mask"] = attention_mask

        # Tokenizers can emit fields such as token_type_ids that a custom
        # backbone does not accept. Keep only arguments in its forward API.
        if self.backbone_accepts_var_kwargs:
            backbone_inputs.update(backbone_kwargs)
        else:
            backbone_inputs.update(
                {
                    name: value
                    for name, value in backbone_kwargs.items()
                    if name in self.backbone_argument_names
                }
            )
        outputs = self.backbone(**backbone_inputs)
        hidden = _extract_last_hidden_state(outputs)
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return self.classifier(pooled)


def _read_run_config(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _resolve_model_refs(config: dict[str, Any], args: argparse.Namespace, spec: Any) -> tuple[str, str]:
    model_ref = args.model_path or config.get("model_path") or spec.huggingface_id
    tokenizer_ref = args.tokenizer_path or config.get("tokenizer_path") or model_ref
    return str(model_ref), str(tokenizer_ref)


def _load_backbone(model_name: str, model_ref: str, spec: Any) -> nn.Module:
    if model_name in {"NT-v2", "AgroNT"}:
        model_with_head = AutoModelForMaskedLM.from_pretrained(
            model_ref,
            trust_remote_code=spec.trust_remote_code,
        )
        backbone = getattr(model_with_head, "esm", None)
        if backbone is None:
            raise ValueError(
                f"Loaded {model_name} model does not expose its ESM backbone as .esm."
            )
        return backbone
    backbone = AutoModel.from_pretrained(model_ref, trust_remote_code=spec.trust_remote_code)
    if hasattr(backbone.config, "use_cache"):
        backbone.config.use_cache = False
    return backbone


def _set_random_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_backbone_hidden_size(backbone: nn.Module) -> int:
    config = getattr(backbone, "config", None)
    if config is None:
        raise ValueError("Loaded backbone does not expose a config object.")

    candidate_fields = [
        "hidden_size",
        "d_model",
        "n_embd",
        "dim",
        "embed_dim",
    ]
    for field_name in candidate_fields:
        value = getattr(config, field_name, None)
        if value is not None:
            hidden_size = int(value)
            # PlantCAD2's RCPS backbone concatenates forward and reverse-complement
            # channels, so its sequence output is twice d_model.
            if bool(getattr(config, "rcps", False)):
                hidden_size *= 2
            return hidden_size
    raise ValueError(
        "Unable to resolve backbone hidden size from config. "
        f"Tried fields: {', '.join(candidate_fields)}."
    )


def _build_dataloaders(
    dataset_dir: str | Path,
    tokenizer: Any,
    per_device_train_batch_size: int,
    per_device_eval_batch_size: int,
    distributed: bool = False,
):
    train_dataset = JsonlSequenceDataset(Path(dataset_dir) / "train.jsonl")
    val_dataset = JsonlSequenceDataset(Path(dataset_dir) / "val.jsonl")
    test_dataset = JsonlSequenceDataset(Path(dataset_dir) / "test.jsonl")

    label_to_id = train_dataset.label_to_id
    if val_dataset.label_to_id != label_to_id or test_dataset.label_to_id != label_to_id:
        raise ValueError("train/val/test label spaces do not match.")

    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        sequences = [item["sequence"] for item in batch]
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
        encoded = tokenizer(
            sequences,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        encoded["labels"] = labels
        encoded["metadata"] = [item["metadata"] for item in batch]
        return encoded

    train_sampler = DistributedSampler(train_dataset, shuffle=True) if distributed else None
    val_sampler = DistributedSampler(val_dataset, shuffle=False) if distributed else None
    test_sampler = DistributedSampler(test_dataset, shuffle=False) if distributed else None
    train_loader = DataLoader(
        train_dataset,
        batch_size=per_device_train_batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=per_device_eval_batch_size,
        shuffle=False,
        sampler=val_sampler,
        collate_fn=collate,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=per_device_eval_batch_size,
        shuffle=False,
        sampler=test_sampler,
        collate_fn=collate,
    )
    return train_loader, val_loader, test_loader, train_dataset.id_to_label


def _gather_eval_outputs(
    logits: torch.Tensor,
    labels: torch.Tensor,
    metadata: list[dict[str, Any]],
) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
    if _distributed_enabled():
        gathered: list[Any] = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, (logits, labels, metadata))
        logits = torch.cat([item[0] for item in gathered], dim=0)
        labels = torch.cat([item[1] for item in gathered], dim=0)
        metadata = [record for item in gathered for record in item[2]]

    # DistributedSampler pads evaluation shards by repeating samples. Restore
    # dataset order and remove those repeats before computing metrics and loss.
    indexed_outputs = sorted(
        zip(metadata, logits, labels),
        key=lambda item: int(item[0]["_dataset_index"]),
    )
    unique_outputs: list[tuple[dict[str, Any], torch.Tensor, torch.Tensor]] = []
    seen_indices: set[int] = set()
    for record, sample_logits, sample_label in indexed_outputs:
        dataset_index = int(record["_dataset_index"])
        if dataset_index in seen_indices:
            continue
        seen_indices.add(dataset_index)
        unique_outputs.append((record, sample_logits, sample_label))

    return (
        torch.stack([item[1] for item in unique_outputs]),
        torch.stack([item[2] for item in unique_outputs]),
        [item[0] for item in unique_outputs],
    )


def _compute_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    id_to_label: dict[int, str],
    is_multiclass: bool,
) -> dict[str, float]:
    metrics = _lazy_import_metrics()
    y_true = labels.cpu().numpy()
    y_pred = logits.argmax(dim=-1).cpu().numpy()
    result: dict[str, float] = {}
    result["mcc"] = float(metrics["matthews_corrcoef"](y_true, y_pred))

    if is_multiclass:
        result["macro_f1"] = float(metrics["f1_score"](y_true, y_pred, average="macro"))
        result["balanced_accuracy"] = float(metrics["balanced_accuracy_score"](y_true, y_pred))
        return result

    probs = logits.softmax(dim=-1)[:, 1].cpu().numpy()
    precision, recall, f1, _ = metrics["precision_recall_fscore_support"](
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )
    result["precision"] = float(precision)
    result["recall"] = float(recall)
    result["f1"] = float(f1)
    result["auroc"] = float(metrics["roc_auc_score"](y_true, probs))
    result["auprc"] = float(metrics["average_precision_score"](y_true, probs))
    return result


def _run_eval(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    id_to_label: dict[int, str],
    description: str,
    autocast_dtype: torch.dtype | None = None,
) -> tuple[float, dict[str, float], torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
    loss_fn = nn.CrossEntropyLoss()
    model.eval()
    all_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    all_metadata: list[dict[str, Any]] = []
    total_loss = 0.0
    total_items = 0
    with torch.no_grad():
        progress = tqdm(
            loader,
            desc=description,
            unit="batch",
            dynamic_ncols=True,
            mininterval=1.0,
            disable=not _is_main_process(),
        )
        for batch in progress:
            labels = batch.pop("labels").to(device)
            metadata = batch.pop("metadata", [])
            inputs = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=autocast_dtype is not None and device.type == "cuda",
            ):
                logits = model(**inputs)
            float_logits = logits.float()
            loss = loss_fn(float_logits, labels)
            total_loss += loss.item() * labels.size(0)
            total_items += labels.size(0)
            progress.set_postfix(loss=f"{total_loss / max(total_items, 1):.4f}")
            all_logits.append(float_logits.cpu())
            all_labels.append(labels.cpu())
            all_metadata.extend(metadata)
    logits = torch.cat(all_logits, dim=0)
    labels = torch.cat(all_labels, dim=0)
    logits, labels, all_metadata = _gather_eval_outputs(logits, labels, all_metadata)
    if len(all_metadata) != len(loader.dataset):
        raise RuntimeError(
            f"Evaluation gathered {len(all_metadata)} unique samples, "
            f"expected {len(loader.dataset)}."
        )
    metrics = _compute_metrics(
        logits,
        labels,
        id_to_label=id_to_label,
        is_multiclass=len(id_to_label) > 2,
    )
    metrics["loss"] = float(loss_fn(logits, labels).item())
    return metrics["loss"], metrics, logits, labels, all_metadata


def _safe_compute_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    id_to_label: dict[int, str],
) -> dict[str, float] | None:
    unique = torch.unique(labels)
    if unique.numel() < 2:
        return None
    return _compute_metrics(
        logits,
        labels,
        id_to_label=id_to_label,
        is_multiclass=len(id_to_label) > 2,
    )


def _compute_stratified_test_metrics(
    *,
    config: dict[str, Any],
    logits: torch.Tensor,
    labels: torch.Tensor,
    metadata: list[dict[str, Any]],
    id_to_label: dict[int, str],
) -> dict[str, dict[str, float]]:
    if not metadata:
        return {}

    stratified: dict[str, dict[str, float]] = {}
    is_binary = len(id_to_label) == 2

    if config["eval_axis"] == "hard_negative" and is_binary:
        for tag in BINARY_HARD_NEGATIVE_TAGS:
            indices = [
                index
                for index, item in enumerate(metadata)
                if item["label"] == POSITIVE_LABEL or item["subset_tag"] == tag
            ]
            if not indices:
                continue
            subset_logits = logits[indices]
            subset_labels = labels[indices]
            subset_metrics = _safe_compute_metrics(
                subset_logits,
                subset_labels,
                id_to_label=id_to_label,
            )
            if subset_metrics is None:
                continue
            subset_metrics["sample_count"] = float(len(indices))
            stratified[tag] = subset_metrics
        return stratified

    groups: dict[str, list[int]] = {}
    for index, item in enumerate(metadata):
        groups.setdefault(item["subset_tag"], []).append(index)
    for tag, indices in sorted(groups.items()):
        subset_logits = logits[indices]
        subset_labels = labels[indices]
        subset_metrics = _safe_compute_metrics(
            subset_logits,
            subset_labels,
            id_to_label=id_to_label,
        )
        if subset_metrics is None:
            continue
        subset_metrics["sample_count"] = float(len(indices))
        stratified[tag] = subset_metrics
    return stratified


def _monitor_name(config: dict[str, Any]) -> str:
    return config["early_stopping"]["monitor"].replace("val_", "")


def _monitor_value(metrics: dict[str, float], config: dict[str, Any]) -> float:
    return float(metrics[_monitor_name(config)])


def _save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR | None,
    config: dict[str, Any],
    epoch: int,
    val_metrics: dict[str, float],
    id_to_label: dict[int, str],
) -> None:
    if isinstance(model, FSDP):
        state_config = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, state_config):
            model_state_dict = model.state_dict()
        if _is_main_process():
            payload = {
                "model_state_dict": model_state_dict,
                "optimizer_state_dict": None,
                "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                "run_config": config,
                "epoch": epoch,
                "val_metrics": val_metrics,
                "id_to_label": id_to_label,
            }
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(payload, path)
        dist.barrier()
        return

    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "run_config": config,
        "epoch": epoch,
        "val_metrics": val_metrics,
        "id_to_label": id_to_label,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def _load_checkpoint_model(path: str | Path, model: nn.Module) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu")
    if isinstance(model, FSDP):
        state_config = FullStateDictConfig(offload_to_cpu=True, rank0_only=False)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, state_config):
            model.load_state_dict(checkpoint["model_state_dict"])
        dist.barrier()
    else:
        model.load_state_dict(checkpoint["model_state_dict"])
    return checkpoint


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    scheduler_name: str,
    total_steps: int,
    warmup_ratio: float,
) -> LambdaLR | None:
    if total_steps <= 0:
        return None
    if scheduler_name != "cosine_decay":
        return None

    warmup_steps = max(0, min(total_steps - 1, int(total_steps * warmup_ratio)))

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        progress_numerator = max(0, current_step - warmup_steps)
        progress_denominator = max(1, total_steps - warmup_steps)
        progress = min(progress_numerator / progress_denominator, 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def _set_training_mode(model: nn.Module, *, frozen_backbone: bool) -> None:
    model.train()
    if frozen_backbone:
        unwrapped_model = model.module if isinstance(model, FSDP) else model
        unwrapped_model.backbone.eval()


def _initialize_distributed(args: argparse.Namespace) -> tuple[bool, int, int, torch.device]:
    if args.distributed_strategy == "none":
        device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
        return False, 0, 1, device

    if args.cpu:
        raise ValueError("FSDP requires CUDA; --cpu cannot be used with --distributed-strategy fsdp.")
    if not torch.cuda.is_available():
        raise RuntimeError("FSDP requires CUDA, but CUDA is not available.")
    if "LOCAL_RANK" not in os.environ:
        raise RuntimeError("FSDP must be launched with torchrun.")

    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return True, local_rank, dist.get_world_size(), torch.device("cuda", local_rank)


def _wrap_with_fsdp(model: nn.Module, device: torch.device, precision: str) -> FSDP:
    if precision == "bf16":
        mixed_precision = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            buffer_dtype=torch.bfloat16,
        )
    elif precision == "fp16":
        mixed_precision = MixedPrecision(
            param_dtype=torch.float16,
            reduce_dtype=torch.float16,
            buffer_dtype=torch.float16,
        )
    else:
        mixed_precision = None

    transformer_layer_names = {"EsmLayer", "MixtralDecoderLayer"}
    transformer_layer_classes = {
        type(module)
        for module in model.modules()
        if type(module).__name__ in transformer_layer_names
    }
    auto_wrap_policy = (
        partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls=transformer_layer_classes,
        )
        if transformer_layer_classes
        else None
    )
    return FSDP(
        model,
        auto_wrap_policy=auto_wrap_policy,
        mixed_precision=mixed_precision,
        device_id=device,
        sync_module_states=True,
        use_orig_params=True,
        limit_all_gathers=True,
    )


def train_from_config(args: argparse.Namespace) -> None:
    distributed, local_rank, world_size, device = _initialize_distributed(args)
    config = _read_run_config(args.config)
    spec = get_model_spec(config["model_name"])
    dataset_dir = Path(config["dataset_dir"])
    output_dir = Path(args.output_dir or config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    model_ref, tokenizer_ref = _resolve_model_refs(config, args, spec)
    seed = int(config.get("seed", 13))
    _set_random_seed(seed)

    num_devices = world_size if distributed else max(args.num_devices, 1)
    if distributed and args.num_devices != world_size:
        raise ValueError(
            f"--num-devices={args.num_devices} does not match torchrun world size {world_size}."
        )
    target_global_batch = config["optimizer"]["effective_global_batch_size"]
    per_device_train_batch_size = args.per_device_train_batch_size
    per_device_eval_batch_size = args.per_device_eval_batch_size
    gradient_accumulation_steps = max(
        1,
        math.ceil(target_global_batch / max(1, per_device_train_batch_size * num_devices)),
    )

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_ref, trust_remote_code=spec.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    if tokenizer.pad_token is None:
        raise ValueError(f"Tokenizer for {tokenizer_ref} does not expose a usable pad token.")
    backbone = _load_backbone(config["model_name"], model_ref, spec)

    train_loader, val_loader, test_loader, id_to_label = _build_dataloaders(
        dataset_dir=dataset_dir,
        tokenizer=tokenizer,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        distributed=distributed,
    )

    hidden_size = _resolve_backbone_hidden_size(backbone)
    num_labels = len(id_to_label)
    head_config = config["classifier_head"]
    model = SequenceClassifierWithMLP(
        backbone=backbone,
        input_hidden_size=hidden_size,
        mlp_hidden_size=int(head_config["hidden_size"]),
        num_hidden_layers=int(head_config["num_hidden_layers"]),
        activation_name=str(head_config["activation"]),
        num_labels=num_labels,
        dropout=float(head_config["dropout"]),
        supports_attention_mask=config["model_name"] != "PlantCAD2",
    )

    frozen_backbone = config["mode"] == "frozen_feature"
    if frozen_backbone:
        for parameter in model.backbone.parameters():
            parameter.requires_grad = False

    if args.precision == "bf16":
        autocast_dtype = torch.bfloat16
    elif args.precision == "fp16":
        autocast_dtype = torch.float16
    else:
        autocast_dtype = None

    total_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_param_count = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    if distributed:
        model = _wrap_with_fsdp(model, device, args.precision)
    else:
        model.to(device)
    trainable_params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(config["optimizer"]["learning_rate"]),
        weight_decay=float(config["optimizer"]["weight_decay"]),
    )
    steps_per_epoch = math.ceil(len(train_loader) / gradient_accumulation_steps)
    total_optimizer_steps = steps_per_epoch * int(config["optimizer"]["max_epochs"])
    scheduler = _build_scheduler(
        optimizer,
        scheduler_name=str(config["optimizer"]["scheduler"]),
        total_steps=total_optimizer_steps,
        warmup_ratio=float(config["optimizer"]["warmup_ratio"]),
    )
    loss_fn = nn.CrossEntropyLoss()

    max_epochs = int(config["optimizer"]["max_epochs"])
    patience = int(config["early_stopping"]["patience"])
    best_metric = None
    best_epoch = 0
    best_checkpoint_path = output_dir / "best_checkpoint.pt"
    stale_epochs = 0

    train_log: list[dict[str, Any]] = []

    _print_event(
        {
            "event": "run_started",
                "model_name": config["model_name"],
                "task_name": config["task_name"],
                "eval_axis": config["eval_axis"],
                "mode": config["mode"],
                "device": str(device),
                "distributed_strategy": args.distributed_strategy,
                "world_size": world_size,
                "train_samples": len(train_loader.dataset),
                "val_samples": len(val_loader.dataset),
                "test_samples": len(test_loader.dataset),
                "train_batches_per_epoch": len(train_loader),
                "val_batches_per_epoch": len(val_loader),
                "gradient_accumulation_steps": gradient_accumulation_steps,
                "total_parameters": total_params,
                "trainable_parameters": trainable_param_count,
        }
    )

    for epoch in range(1, max_epochs + 1):
        if distributed:
            train_loader.sampler.set_epoch(epoch)
        _set_training_mode(model, frozen_backbone=frozen_backbone)
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        running_items = 0
        optimizer_steps = 0
        progress = tqdm(
            train_loader,
            desc=f"train epoch {epoch}/{max_epochs}",
            unit="batch",
            dynamic_ncols=True,
            mininterval=1.0,
            disable=not _is_main_process(),
        )
        for step, batch in enumerate(progress, start=1):
            labels = batch.pop("labels").to(device)
            batch.pop("metadata", None)
            inputs = {key: value.to(device) for key, value in batch.items()}
            is_update_step = (
                step % gradient_accumulation_steps == 0 or step == len(train_loader)
            )
            sync_context = (
                model.no_sync()
                if isinstance(model, FSDP) and not is_update_step
                else nullcontext()
            )
            with sync_context:
                with torch.autocast(
                    device_type=device.type,
                    dtype=autocast_dtype,
                    enabled=autocast_dtype is not None and device.type == "cuda",
                ):
                    logits = model(**inputs)
                    loss = loss_fn(logits, labels) / gradient_accumulation_steps
                loss.backward()
            running_loss += loss.item() * labels.size(0) * gradient_accumulation_steps
            running_items += labels.size(0)

            if is_update_step:
                if config["optimizer"].get("gradient_clipping") is not None:
                    max_norm = float(config["optimizer"]["gradient_clipping"])
                    if isinstance(model, FSDP):
                        model.clip_grad_norm_(max_norm)
                    else:
                        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1

            if step == 1 or step % 50 == 0 or step == len(train_loader):
                progress.set_postfix(
                    loss=f"{running_loss / max(running_items, 1):.4f}",
                    lr=f"{optimizer.param_groups[0]['lr']:.3e}",
                    optimizer_step=optimizer_steps,
                )

        train_totals = torch.tensor([running_loss, running_items], dtype=torch.float64, device=device)
        if distributed:
            dist.all_reduce(train_totals, op=dist.ReduceOp.SUM)
        train_loss = float(train_totals[0].item() / max(train_totals[1].item(), 1.0))
        _, val_metrics, _, _, _ = _run_eval(
            model,
            val_loader,
            device,
            id_to_label=id_to_label,
            description=f"val epoch {epoch}/{max_epochs}",
            autocast_dtype=autocast_dtype,
        )
        monitor_value = _monitor_value(val_metrics, config)
        train_log.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_metrics": val_metrics,
                "gradient_accumulation_steps": gradient_accumulation_steps,
                "optimizer_steps": optimizer_steps,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
        )

        improved = best_metric is None or monitor_value > best_metric
        if improved:
            best_metric = monitor_value
            best_epoch = epoch
            stale_epochs = 0
            _save_checkpoint(
                best_checkpoint_path,
                model,
                optimizer,
                scheduler,
                config,
                epoch,
                val_metrics,
                id_to_label,
            )
        else:
            stale_epochs += 1

        _print_event(
            {
                "event": "epoch_completed",
                    "epoch": epoch,
                    "max_epochs": max_epochs,
                    "train_loss": train_loss,
                    "val_metrics": val_metrics,
                    "monitor_value": monitor_value,
                    "best_metric": best_metric,
                    "best_epoch": best_epoch,
                    "checkpoint_updated": improved,
                    "stale_epochs": stale_epochs,
                    "early_stopping_patience": patience,
                    "optimizer_steps": optimizer_steps,
            }
        )
        if stale_epochs >= patience:
            _print_event(
                {
                    "event": "early_stopping",
                        "epoch": epoch,
                        "best_epoch": best_epoch,
                        "best_metric": best_metric,
                }
            )
            break

    checkpoint = _load_checkpoint_model(best_checkpoint_path, model)
    if not distributed:
        model.to(device)
    _, test_metrics, test_logits, test_labels, test_metadata = _run_eval(
        model,
        test_loader,
        device,
        id_to_label=id_to_label,
        description=f"test best epoch {best_epoch}",
        autocast_dtype=autocast_dtype,
    )
    stratified_test_metrics = _compute_stratified_test_metrics(
        config=config,
        logits=test_logits,
        labels=test_labels,
        metadata=test_metadata,
        id_to_label=id_to_label,
    )

    summary = {
        "model_name": config["model_name"],
        "model_ref": model_ref,
        "tokenizer_ref": tokenizer_ref,
        "task_name": config["task_name"],
        "eval_axis": config["eval_axis"],
        "mode": config["mode"],
        "best_epoch": best_epoch,
        "best_val_metric": best_metric,
        "best_checkpoint": str(best_checkpoint_path),
        "test_metrics": test_metrics,
        "stratified_test_metrics": stratified_test_metrics,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "per_device_train_batch_size": per_device_train_batch_size,
        "per_device_eval_batch_size": per_device_eval_batch_size,
        "precision": args.precision,
        "distributed_strategy": args.distributed_strategy,
        "world_size": world_size,
        "scheduler": config["optimizer"]["scheduler"],
        "warmup_ratio": config["optimizer"]["warmup_ratio"],
        "seed": seed,
    }

    if _is_main_process():
        (output_dir / "train_log.json").write_text(
            json.dumps(train_log, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (output_dir / "run_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    if distributed:
        dist.barrier()
    _print_event({"event": "run_completed", **summary})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rice_benchmark.manual_runner")
    parser.add_argument("--config", required=True)
    parser.add_argument("--per-device-train-batch-size", type=int, required=True)
    parser.add_argument("--per-device-eval-batch-size", type=int, required=True)
    parser.add_argument("--num-devices", type=int, default=1)
    parser.add_argument("--distributed-strategy", choices=["none", "fsdp"], default="none")
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="bf16")
    parser.add_argument("--output-dir")
    parser.add_argument("--model-path")
    parser.add_argument("--tokenizer-path")
    parser.add_argument("--cpu", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        train_from_config(args)
    finally:
        if _distributed_enabled():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()

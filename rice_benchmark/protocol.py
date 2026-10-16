from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .tasks import TASK_ACCEPTOR, TASK_DONOR, TASK_TIS, TASK_TTS, TASK_UTR3WAY

MODEL_NAMES = ["PlantCAD2", "AgroNT", "OneGenomeRice", "DNABERT-2", "NT-v2"]
MODE_FROZEN = "frozen_feature"
MODE_FINETUNE = "fine_tuning"
TASK_NAMES = [TASK_DONOR, TASK_ACCEPTOR, TASK_TIS, TASK_TTS, TASK_UTR3WAY]


@dataclass(frozen=True)
class MLPHeadConfig:
    hidden_size: int = 512
    activation: str = "GELU"
    dropout: float = 0.1
    num_hidden_layers: int = 1


@dataclass(frozen=True)
class EarlyStoppingConfig:
    enabled: bool
    monitor: str
    mode: str
    patience: int
    eval_frequency: str
    save_best_checkpoint: bool
    test_uses_best_checkpoint: bool


@dataclass(frozen=True)
class OptimizerConfig:
    name: str
    learning_rate: float
    weight_decay: float
    effective_global_batch_size: int
    max_epochs: int
    scheduler: str
    warmup_ratio: float
    gradient_clipping: float | None = None


@dataclass(frozen=True)
class RunConfig:
    model_name: str
    model_path: str | None
    tokenizer_path: str | None
    task_name: str
    eval_axis: str
    mode: str
    dataset_dir: str
    output_dir: str
    window_size: int
    seed: int
    classifier_head: MLPHeadConfig
    optimizer: OptimizerConfig
    early_stopping: EarlyStoppingConfig


def _monitor_for_task(task_name: str) -> tuple[str, str]:
    if task_name == TASK_UTR3WAY:
        return "val_macro_f1", "max"
    return "val_mcc", "max"


def _optimizer_for_mode(mode: str) -> OptimizerConfig:
    if mode == MODE_FROZEN:
        return OptimizerConfig(
            name="AdamW",
            learning_rate=1e-3,
            weight_decay=0.01,
            effective_global_batch_size=256,
            max_epochs=100,
            scheduler="cosine_decay",
            warmup_ratio=0.06,
        )
    if mode == MODE_FINETUNE:
        return OptimizerConfig(
            name="AdamW",
            learning_rate=1e-4,
            weight_decay=0.01,
            effective_global_batch_size=64,
            max_epochs=40,
            scheduler="cosine_decay",
            warmup_ratio=0.06,
            gradient_clipping=1.0,
        )
    raise ValueError(f"Unsupported mode {mode!r}.")


def make_run_config(
    *,
    model_name: str,
    model_path: str | None,
    tokenizer_path: str | None,
    task_name: str,
    eval_axis: str,
    mode: str,
    dataset_dir: str,
    output_dir: str,
    window_size: int = 512,
    seed: int = 13,
) -> RunConfig:
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unsupported model {model_name!r}.")
    if task_name not in TASK_NAMES:
        raise ValueError(f"Unsupported task {task_name!r}.")
    monitor, monitor_mode = _monitor_for_task(task_name)
    return RunConfig(
        model_name=model_name,
        model_path=model_path,
        tokenizer_path=tokenizer_path,
        task_name=task_name,
        eval_axis=eval_axis,
        mode=mode,
        dataset_dir=dataset_dir,
        output_dir=output_dir,
        window_size=window_size,
        seed=seed,
        classifier_head=MLPHeadConfig(),
        optimizer=_optimizer_for_mode(mode),
        early_stopping=EarlyStoppingConfig(
            enabled=True,
            monitor=monitor,
            mode=monitor_mode,
            patience=5,
            eval_frequency="every_epoch",
            save_best_checkpoint=True,
            test_uses_best_checkpoint=True,
        ),
    )


def write_run_config(path: str | Path, config: RunConfig) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(asdict(config), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

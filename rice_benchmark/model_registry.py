from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    benchmark_name: str
    huggingface_id: str
    trust_remote_code: bool = True
    suggested_precision: str = "bf16"
    suggested_train_micro_batch: int = 4
    suggested_eval_micro_batch: int = 8


MODEL_SPECS: dict[str, ModelSpec] = {
    "DNABERT-2": ModelSpec(
        benchmark_name="DNABERT-2",
        huggingface_id="zhihan1996/DNABERT-2-117M",
        suggested_precision="fp16",
        suggested_train_micro_batch=8,
        suggested_eval_micro_batch=16,
    ),
    "NT-v2": ModelSpec(
        benchmark_name="NT-v2",
        huggingface_id="InstaDeepAI/nucleotide-transformer-v2-500m-multi-species",
        suggested_precision="bf16",
        suggested_train_micro_batch=2,
        suggested_eval_micro_batch=4,
    ),
    "AgroNT": ModelSpec(
        benchmark_name="AgroNT",
        huggingface_id="InstaDeepAI/agro-nucleotide-transformer-1b",
        suggested_precision="bf16",
        suggested_train_micro_batch=2,
        suggested_eval_micro_batch=4,
    ),
    "PlantCAD2": ModelSpec(
        benchmark_name="PlantCAD2",
        huggingface_id="kuleshov-group/PlantCAD2-Medium-l48-d1024",
        suggested_precision="bf16",
        suggested_train_micro_batch=4,
        suggested_eval_micro_batch=8,
    ),
    "OneGenomeRice": ModelSpec(
        benchmark_name="OneGenomeRice",
        huggingface_id="ZhejiangLab/OneGenomeRice",
        suggested_precision="bf16",
        suggested_train_micro_batch=1,
        suggested_eval_micro_batch=2,
    ),
}


def get_model_spec(model_name: str) -> ModelSpec:
    if model_name not in MODEL_SPECS:
        raise ValueError(f"Unsupported benchmark model {model_name!r}.")
    return MODEL_SPECS[model_name]

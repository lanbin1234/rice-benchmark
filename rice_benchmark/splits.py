from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path

from .schemas import GenomeSplitEntry, GenomeSplitUnit, SequenceRecord, SplitManifestEntry, SplitUnit


def _normalize_ratios(ratios: dict[str, float]) -> dict[str, float]:
    total = sum(ratios.values())
    if total <= 0:
        raise ValueError("Split ratios must sum to a positive value.")
    return {name: value / total for name, value in ratios.items()}


def make_split_units(
    sequences: dict[str, SequenceRecord],
    *,
    block_size: int | None = None,
    min_block_size: int = 1_000_000,
    target_unit_count: int | None = None,
    weights_by_seqid: dict[str, float] | None = None,
) -> list[SplitUnit]:
    has_explicit_weights = weights_by_seqid is not None
    weights_by_seqid = weights_by_seqid or {}
    lengths = {seqid: record.length for seqid, record in sequences.items()}
    total_length = sum(lengths.values())

    if target_unit_count is not None and target_unit_count < 1:
        raise ValueError("target_unit_count must be at least 1.")

    if block_size is None and target_unit_count and len(sequences) < target_unit_count:
        inferred = max(min_block_size, math.ceil(total_length / target_unit_count))
        block_size = inferred

    units: list[SplitUnit] = []
    for seqid, record in sorted(sequences.items()):
        if has_explicit_weights:
            seq_weight = float(weights_by_seqid.get(seqid, 0.0))
        else:
            seq_weight = float(record.length)
        if block_size is None or record.length <= block_size:
            units.append(
                SplitUnit(
                    block_id=f"{seqid}:0-{record.length}",
                    seqid=seqid,
                    start=0,
                    end=record.length,
                    weight=seq_weight,
                )
            )
            continue

        base_weight_per_bp = seq_weight / record.length if record.length else 0.0
        for start in range(0, record.length, block_size):
            end = min(start + block_size, record.length)
            units.append(
                SplitUnit(
                    block_id=f"{seqid}:{start}-{end}",
                    seqid=seqid,
                    start=start,
                    end=end,
                    weight=(end - start) * base_weight_per_bp,
                )
            )
    return units


def assign_split_manifest(
    units: list[SplitUnit],
    *,
    ratios: dict[str, float],
    seed: int = 13,
    split_count_targets: dict[str, int] | None = None,
) -> list[SplitManifestEntry]:
    if not units:
        raise ValueError("At least one split unit is required.")
    normalized = _normalize_ratios(ratios)
    if split_count_targets is not None:
        unknown = set(split_count_targets) - set(normalized)
        if unknown:
            raise ValueError(f"Unknown split names in split_count_targets: {sorted(unknown)}")
        missing = set(normalized) - set(split_count_targets)
        if missing:
            raise ValueError(f"Missing split count targets for: {sorted(missing)}")
        if sum(split_count_targets.values()) != len(units):
            raise ValueError(
                "When split_count_targets is provided, its counts must sum to the number of split units."
            )
    total_weight = sum(unit.weight for unit in units)
    targets = {name: total_weight * ratio for name, ratio in normalized.items()}
    current = defaultdict(float)
    current_counts = defaultdict(int)
    assignments: list[SplitManifestEntry] = []
    rng = random.Random(seed)

    shuffled = list(units)
    rng.shuffle(shuffled)
    ordered = sorted(shuffled, key=lambda item: (item.weight, item.length), reverse=True)

    for unit in ordered:
        candidate_splits = list(normalized)
        if split_count_targets is not None:
            candidate_splits = [
                name
                for name in normalized
                if current_counts[name] < split_count_targets[name]
            ]
            if not candidate_splits:
                raise ValueError("No split remains available for unit assignment.")
        deficits = {
            name: targets[name] - current[name]
            for name in candidate_splits
        }
        split_name = max(
            candidate_splits,
            key=lambda name: (
                deficits[name],
                normalized[name],
                split_count_targets[name] - current_counts[name] if split_count_targets is not None else 0,
                name,
            ),
        )
        current[split_name] += unit.weight
        current_counts[split_name] += 1
        assignments.append(
            SplitManifestEntry(
                split=split_name,
                block_id=unit.block_id,
                seqid=unit.seqid,
                start=unit.start,
                end=unit.end,
                weight=unit.weight,
            )
        )

    assignments.sort(key=lambda item: (item.split, item.seqid, item.start, item.end))
    return assignments


def assign_genome_split_manifest(
    units: list[GenomeSplitUnit],
    *,
    ratios: dict[str, float],
    seed: int = 13,
    split_count_targets: dict[str, int] | None = None,
) -> list[GenomeSplitEntry]:
    if not units:
        raise ValueError("At least one genome split unit is required.")
    normalized = _normalize_ratios(ratios)
    if split_count_targets is not None:
        unknown = set(split_count_targets) - set(normalized)
        if unknown:
            raise ValueError(f"Unknown split names in split_count_targets: {sorted(unknown)}")
        missing = set(normalized) - set(split_count_targets)
        if missing:
            raise ValueError(f"Missing split count targets for: {sorted(missing)}")
        if sum(split_count_targets.values()) != len(units):
            raise ValueError(
                "When split_count_targets is provided, its counts must sum to the number of genomes."
            )

    total_weight = sum(unit.weight for unit in units)
    targets = {name: total_weight * ratio for name, ratio in normalized.items()}
    current = defaultdict(float)
    current_counts = defaultdict(int)
    assignments: list[GenomeSplitEntry] = []
    rng = random.Random(seed)

    shuffled = list(units)
    rng.shuffle(shuffled)
    ordered = sorted(shuffled, key=lambda item: item.weight, reverse=True)

    for unit in ordered:
        candidate_splits = list(normalized)
        if split_count_targets is not None:
            candidate_splits = [
                name
                for name in normalized
                if current_counts[name] < split_count_targets[name]
            ]
            if not candidate_splits:
                raise ValueError("No split remains available for genome assignment.")

        deficits = {
            name: targets[name] - current[name]
            for name in candidate_splits
        }
        split_name = max(
            candidate_splits,
            key=lambda name: (
                deficits[name],
                normalized[name],
                split_count_targets[name] - current_counts[name] if split_count_targets is not None else 0,
                name,
            ),
        )
        current[split_name] += unit.weight
        current_counts[split_name] += 1
        assignments.append(
            GenomeSplitEntry(
                split=split_name,
                cultivar=unit.cultivar,
                fasta=unit.fasta,
                gff3=unit.gff3,
                weight=unit.weight,
                stats_json=unit.stats_json,
            )
        )

    assignments.sort(key=lambda item: (item.split, item.cultivar))
    return assignments


def summarize_manifest(entries: list[SplitManifestEntry]) -> dict[str, object]:
    by_split: dict[str, dict[str, float | int]] = defaultdict(lambda: {"block_count": 0, "weight": 0.0, "bp": 0})
    for entry in entries:
        payload = by_split[entry.split]
        payload["block_count"] += 1
        payload["weight"] += entry.weight
        payload["bp"] += entry.end - entry.start
    return {
        "splits": {name: payload for name, payload in sorted(by_split.items())},
    }


def summarize_genome_manifest(entries: list[GenomeSplitEntry]) -> dict[str, object]:
    by_split: dict[str, dict[str, float | int]] = defaultdict(
        lambda: {"genome_count": 0, "weight": 0.0}
    )
    for entry in entries:
        payload = by_split[entry.split]
        payload["genome_count"] += 1
        payload["weight"] += entry.weight
    return {
        "splits": {name: payload for name, payload in sorted(by_split.items())},
    }


def write_manifest(path: str | Path, entries: list[SplitManifestEntry], summary: dict[str, object]) -> None:
    payload = {
        "entries": [entry.__dict__ for entry in entries],
        "summary": summary,
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_genome_manifest(path: str | Path, entries: list[GenomeSplitEntry], summary: dict[str, object]) -> None:
    payload = {
        "entries": [entry.__dict__ for entry in entries],
        "summary": summary,
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")

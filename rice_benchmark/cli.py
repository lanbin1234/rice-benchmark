from __future__ import annotations

import argparse
import json
from pathlib import Path

from .dataset import (
    DEFAULT_BINARY_TARGET_PER_CLASS,
    DEFAULT_BINARY_TARGET_PER_CLASS_BY_SPLIT,
    DEFAULT_MULTICLASS_TARGET_PER_CLASS,
    DEFAULT_MULTICLASS_TARGET_PER_CLASS_BY_SPLIT,
    build_binary_site_dataset,
    build_cultivar_binary_site_dataset,
    build_utr_three_class_dataset,
    export_positive_site_samples,
    export_utr_three_class_samples,
    group_samples_by_split,
    load_manifest,
    plan_binary_target,
    plan_multiclass_target,
    sample_binary_splits_to_target,
    sample_cultivar_binary_splits_to_target,
    sample_cultivar_multiclass_splits_to_target,
    sample_hard_negative_binary_splits_to_target,
    sample_multiclass_splits_to_target_nonoverlap,
    sample_multiclass_splits_to_target,
    write_jsonl,
    write_split_outputs,
)
from .fasta import load_fasta
from .gff3 import build_transcript_models, parse_gff3
from .model_registry import MODEL_SPECS, get_model_spec
from .protocol import MODEL_NAMES, MODE_FINETUNE, MODE_FROZEN, make_run_config, write_run_config
from .schemas import GenomeSplitEntry, GenomeSplitUnit
from .splits import (
    assign_genome_split_manifest,
    assign_split_manifest,
    make_split_units,
    summarize_genome_manifest,
    summarize_manifest,
    write_genome_manifest,
    write_manifest,
)
from .tasks import (
    TASK_ACCEPTOR,
    TASK_DONOR,
    TASK_TIS,
    TASK_TTS,
    TASK_UTR3WAY,
    summarize_candidate_capacity,
)

BINARY_TASKS = [TASK_DONOR, TASK_ACCEPTOR, TASK_TIS, TASK_TTS]
ALL_TASKS = BINARY_TASKS + [TASK_UTR3WAY]


def _parse_ratios(items: list[str]) -> dict[str, float]:
    ratios: dict[str, float] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected split ratio in name=value format, got {item!r}.")
        name, value = item.split("=", 1)
        ratios[name] = float(value)
    return ratios


def _parse_int_mapping(items: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected split count in name=value format, got {item!r}.")
        name, value = item.split("=", 1)
        counts[name] = int(value)
    return counts


def _filter_sequences_by_name(
    sequences: dict,
    *,
    include_seqids: list[str] | None,
    exclude_seqids: list[str] | None,
) -> dict:
    include_set = set(include_seqids or [])
    exclude_set = set(exclude_seqids or [])
    filtered = {}
    for seqid, record in sequences.items():
        if include_set and seqid not in include_set:
            continue
        if seqid in exclude_set:
            continue
        filtered[seqid] = record
    if not filtered:
        raise ValueError("No sequences remain after applying include/exclude seqid filters.")
    return filtered


def _load_weights(stats_json: str | Path | None, weight_key: str) -> dict[str, float] | None:
    if stats_json is None:
        return None
    if weight_key == "bp":
        return None
    payload = json.loads(Path(stats_json).read_text(encoding="utf-8"))
    by_seqid = payload.get("by_seqid", {})
    weights: dict[str, float] = {}
    for seqid, stats in by_seqid.items():
        if weight_key == "total_events":
            weights[seqid] = float(
                stats.get("splice_donor", 0)
                + stats.get("splice_acceptor", 0)
                + stats.get("translation_start", 0)
                + stats.get("translation_stop", 0)
            )
            continue
        weights[seqid] = float(stats.get(weight_key, 0))
    return weights


def _weight_from_capacity_payload(payload: dict[str, object], weight_key: str) -> float:
    if weight_key == "bp":
        raise ValueError("bp should be handled outside _weight_from_capacity_payload.")
    totals = payload.get("totals", {})
    if not isinstance(totals, dict):
        raise ValueError("Capacity stats JSON is missing a top-level 'totals' object.")
    if weight_key == "total_events":
        return float(
            totals.get("splice_donor", 0)
            + totals.get("splice_acceptor", 0)
            + totals.get("translation_start", 0)
            + totals.get("translation_stop", 0)
        )
    return float(totals.get(weight_key, 0))


def _dump_json(payload: object, output: str | None) -> None:
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if output:
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        return
    print(text)


def _manifest_entries_by_split(
    manifest_by_seqid: dict[str, list],
) -> dict[str, list[dict[str, object]]]:
    payload: dict[str, list[dict[str, object]]] = {}
    for entries in manifest_by_seqid.values():
        for entry in entries:
            payload.setdefault(entry.split, []).append(
                {
                    "block_id": entry.block_id,
                    "seqid": entry.seqid,
                    "start": entry.start,
                    "end": entry.end,
                    "weight": entry.weight,
                }
            )
    for split in payload:
        payload[split].sort(key=lambda item: (item["seqid"], item["start"], item["end"]))
    return payload


def _whole_genome_test_entries(sequences: dict, *, cultivar: str) -> list[dict[str, object]]:
    entries: list[dict[str, object]] = []
    for seqid, record in sorted(sequences.items()):
        entries.append(
            {
                "block_id": f"{cultivar}:{seqid}:0-{record.length}",
                "seqid": seqid,
                "start": 0,
                "end": record.length,
                "weight": record.length,
            }
        )
    return entries


def _load_genome_spec_payload(path: str | Path) -> list[dict[str, object]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("genomes", [])
    if not isinstance(payload, list):
        raise ValueError("Genome spec JSON must be a list or an object with a 'genomes' list.")
    if not payload:
        raise ValueError("Genome spec JSON is empty.")
    return payload


def _load_multi_genome_specs(path: str | Path) -> list[dict[str, str]]:
    payload = _load_genome_spec_payload(path)
    specs: list[dict[str, str]] = []
    for item in payload:
        cultivar = item.get("cultivar")
        fasta = item.get("fasta")
        gff3 = item.get("gff3")
        manifest = item.get("manifest")
        if not isinstance(cultivar, str) or not cultivar:
            raise ValueError("Each multi-genome spec must include a non-empty 'cultivar'.")
        if not isinstance(fasta, str) or not fasta:
            raise ValueError(f"Multi-genome spec for cultivar {cultivar!r} is missing 'fasta'.")
        if not isinstance(gff3, str) or not gff3:
            raise ValueError(f"Multi-genome spec for cultivar {cultivar!r} is missing 'gff3'.")
        if not isinstance(manifest, str) or not manifest:
            raise ValueError(f"Multi-genome spec for cultivar {cultivar!r} is missing 'manifest'.")
        specs.append(
            {
                "cultivar": cultivar,
                "fasta": fasta,
                "gff3": gff3,
                "manifest": manifest,
            }
        )
    return specs


def _genome_weight_from_spec(item: dict[str, object], weight_key: str) -> float:
    fasta = item.get("fasta")
    if not isinstance(fasta, str) or not fasta:
        raise ValueError("Each genome spec must include a non-empty 'fasta'.")
    if weight_key == "bp":
        sequences = load_fasta(fasta)
        return float(sum(record.length for record in sequences.values()))

    stats_json = item.get("stats_json")
    if not isinstance(stats_json, str) or not stats_json:
        cultivar = item.get("cultivar", "<unknown>")
        raise ValueError(
            f"Genome spec for cultivar {cultivar!r} must provide 'stats_json' when weight_key is not 'bp'."
        )
    payload = json.loads(Path(stats_json).read_text(encoding="utf-8"))
    return _weight_from_capacity_payload(payload, weight_key)


def _attach_split_definition(
    split_stats: dict[str, dict[str, object]],
    split_entries: dict[str, list[dict[str, object]]],
) -> dict[str, dict[str, object]]:
    enriched: dict[str, dict[str, object]] = {}
    for split, payload in split_stats.items():
        enriched[split] = dict(payload)
        enriched[split]["split_definition"] = split_entries.get(split, [])
    return enriched


def _targets_from_args(args: argparse.Namespace, *, is_binary: bool) -> dict[str, int]:
    if getattr(args, "target_per_class_by_split", None):
        targets = _parse_int_mapping(args.target_per_class_by_split)
    elif getattr(args, "target_per_class", None) is not None:
        targets = {split: args.target_per_class for split in ("train", "val", "test")}
    elif getattr(args, "use_doc_default_target", False):
        defaults = (
            DEFAULT_BINARY_TARGET_PER_CLASS_BY_SPLIT
            if is_binary
            else DEFAULT_MULTICLASS_TARGET_PER_CLASS_BY_SPLIT
        )
        targets = dict(defaults)
    else:
        raise ValueError(
            "You must set --target-per-class-by-split, --target-per-class, "
            "or pass --use-doc-default-target."
        )

    expected = {"train", "val", "test"}
    missing = expected - set(targets)
    unknown = set(targets) - expected
    if missing:
        raise ValueError(f"Missing target-per-class values for splits: {sorted(missing)}")
    if unknown:
        raise ValueError(f"Unknown target-per-class split names: {sorted(unknown)}")
    invalid = {split: target for split, target in targets.items() if target <= 0}
    if invalid:
        raise ValueError(f"Target-per-class values must be positive: {invalid}")
    return targets


def _add_target_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--target-per-class-by-split",
        nargs="+",
        metavar="SPLIT=COUNT",
        help="Per-class targets for train/val/test, for example train=16000 val=2000 test=2000.",
    )
    group.add_argument(
        "--target-per-class",
        type=int,
        help="Legacy uniform per-class target applied independently to every split.",
    )
    group.add_argument(
        "--use-doc-default-target",
        action="store_true",
        help="Use documented 8:1:1 targets: binary 16000/2000/2000 or multiclass 8000/1000/1000.",
    )


def _ensure_expected_splits(
    by_split: dict[str, list],
    *,
    expected_splits: tuple[str, ...] = ("train", "val", "test"),
) -> dict[str, list]:
    normalized = {split: list(items) for split, items in by_split.items()}
    for split in expected_splits:
        normalized.setdefault(split, [])
    return normalized


def _multi_genome_split_entries_by_split(
    specs: list[dict[str, str]],
) -> dict[str, list[dict[str, object]]]:
    payload: dict[str, list[dict[str, object]]] = {}
    for spec in specs:
        manifest = load_manifest(spec["manifest"])
        split_entries = _manifest_entries_by_split(manifest)
        for split, entries in split_entries.items():
            for entry in entries:
                payload.setdefault(split, []).append(
                    {
                        "cultivar": spec["cultivar"],
                        "manifest": spec["manifest"],
                        **entry,
                    }
                )
    for split in payload:
        payload[split].sort(key=lambda item: (item["cultivar"], item["seqid"], item["start"], item["end"]))
    return payload


def _load_single_cultivar_inputs(fasta: str, gff3: str) -> tuple[dict, dict]:
    sequences = load_fasta(fasta)
    transcripts = build_transcript_models(parse_gff3(gff3))
    return sequences, transcripts


def _build_multi_genome_hard_negative_candidates(args: argparse.Namespace) -> tuple[dict[str, list], list[dict[str, str]]]:
    specs = _load_multi_genome_specs(args.genome_specs_json)
    all_samples: list = []
    for index, spec in enumerate(specs):
        sequences, transcripts = _load_single_cultivar_inputs(spec["fasta"], spec["gff3"])
        manifest = load_manifest(spec["manifest"])
        per_genome_seed = args.seed + index * 997
        if args.task in BINARY_TASKS:
            samples = build_binary_site_dataset(
                task_name=args.task,
                transcripts=transcripts,
                sequences=sequences,
                window_size=args.window_size,
                cultivar=spec["cultivar"],
                eval_axis="hard_negative",
                manifest_by_seqid=manifest,
                split_override=None,
                include_hard_negatives=True,
                seed=per_genome_seed,
                standard_stride=args.standard_stride,
                min_anchor_distance=args.min_anchor_distance,
                hard_near_distance=args.hard_near_distance,
                per_transcript_cap=args.per_transcript_cap,
                gc_matched_per_transcript_cap=args.gc_matched_per_transcript_cap,
            )
        else:
            samples = build_utr_three_class_dataset(
                transcripts=transcripts,
                sequences=sequences,
                window_size=args.window_size,
                boundary_slack=args.boundary_slack,
                step_size=args.step_size,
                cultivar=spec["cultivar"],
                eval_axis="hard_negative",
                manifest_by_seqid=manifest,
                split_override=None,
                include_hard_cases=True,
                hard_boundary_distance=args.hard_boundary_distance,
                short_region_margin=args.short_region_margin,
            )
        all_samples.extend(samples)
    return _ensure_expected_splits(group_samples_by_split(all_samples)), specs


def _build_hard_negative_candidates(args: argparse.Namespace) -> dict[str, list]:
    sequences, transcripts = _load_single_cultivar_inputs(args.fasta, args.gff3)
    manifest = load_manifest(args.manifest)
    if args.task in BINARY_TASKS:
        samples = build_binary_site_dataset(
            task_name=args.task,
            transcripts=transcripts,
            sequences=sequences,
            window_size=args.window_size,
            cultivar=args.cultivar,
            eval_axis="hard_negative",
            manifest_by_seqid=manifest,
            split_override=None,
            include_hard_negatives=True,
            seed=args.seed,
            standard_stride=args.standard_stride,
            min_anchor_distance=args.min_anchor_distance,
            hard_near_distance=args.hard_near_distance,
            per_transcript_cap=args.per_transcript_cap,
            gc_matched_per_transcript_cap=args.gc_matched_per_transcript_cap,
        )
    else:
        samples = build_utr_three_class_dataset(
            transcripts=transcripts,
            sequences=sequences,
            window_size=args.window_size,
            boundary_slack=args.boundary_slack,
            step_size=args.step_size,
            cultivar=args.cultivar,
            eval_axis="hard_negative",
            manifest_by_seqid=manifest,
            split_override=None,
            include_hard_cases=True,
            hard_boundary_distance=args.hard_boundary_distance,
            short_region_margin=args.short_region_margin,
        )
    return _ensure_expected_splits(group_samples_by_split(samples))


def _build_cultivar_genome_candidates(
    *,
    fasta: str,
    gff3: str,
    cultivar: str,
    manifest_path: str | None,
    split_override: str | None,
    args: argparse.Namespace,
    seed: int,
) -> list:
    sequences, transcripts = _load_single_cultivar_inputs(fasta, gff3)
    manifest = load_manifest(manifest_path) if manifest_path else None
    if args.task in BINARY_TASKS:
        return build_cultivar_binary_site_dataset(
            task_name=args.task,
            transcripts=transcripts,
            sequences=sequences,
            window_size=args.window_size,
            cultivar=cultivar,
            manifest_by_seqid=manifest,
            split_override=split_override,
            seed=seed,
            standard_stride=args.standard_stride,
            per_transcript_cap=args.per_transcript_cap,
        )
    return build_utr_three_class_dataset(
            transcripts=transcripts,
            sequences=sequences,
            window_size=args.window_size,
            boundary_slack=args.boundary_slack,
            step_size=args.step_size,
            cultivar=cultivar,
            eval_axis="cultivar_held_out",
            manifest_by_seqid=manifest,
            split_override=split_override,
            include_hard_cases=False,
            hard_boundary_distance=args.hard_boundary_distance,
            short_region_margin=args.short_region_margin,
        )


def _build_cultivar_candidates(args: argparse.Namespace) -> dict[str, list]:
    trainval_samples = _build_cultivar_genome_candidates(
        fasta=args.train_fasta,
        gff3=args.train_gff3,
        cultivar=args.train_cultivar,
        manifest_path=args.train_manifest,
        split_override=None,
        args=args,
        seed=args.seed,
    )
    test_samples = _build_cultivar_genome_candidates(
        fasta=args.test_fasta,
        gff3=args.test_gff3,
        cultivar=args.test_cultivar,
        manifest_path=None,
        split_override="test",
        args=args,
        seed=args.seed + 997,
    )

    by_split = group_samples_by_split(trainval_samples)
    by_split["test"] = list(test_samples)
    return _ensure_expected_splits(by_split)


def _build_multi_genome_cultivar_candidates(
    args: argparse.Namespace,
) -> tuple[dict[str, list], list[dict[str, str]], dict]:
    train_specs = _load_multi_genome_specs(args.train_genome_specs_json)
    all_trainval_samples: list = []
    for index, spec in enumerate(train_specs):
        samples = _build_cultivar_genome_candidates(
            fasta=spec["fasta"],
            gff3=spec["gff3"],
            cultivar=spec["cultivar"],
            manifest_path=spec["manifest"],
            split_override=None,
            args=args,
            seed=args.seed + index * 997,
        )
        all_trainval_samples.extend(sample for sample in samples if sample.split in {"train", "val"})

    test_sequences = load_fasta(args.test_fasta)
    test_samples = _build_cultivar_genome_candidates(
        fasta=args.test_fasta,
        gff3=args.test_gff3,
        cultivar=args.test_cultivar,
        manifest_path=None,
        split_override="test",
        args=args,
        seed=args.seed + len(train_specs) * 997,
    )
    by_split = group_samples_by_split(all_trainval_samples)
    by_split["test"] = list(test_samples)
    return _ensure_expected_splits(by_split), train_specs, test_sequences


def cmd_capacity_stats(args: argparse.Namespace) -> None:
    transcripts = build_transcript_models(parse_gff3(args.gff3))
    payload = summarize_candidate_capacity(
        transcripts,
        window_size=args.window_size,
        boundary_slack=args.boundary_slack,
        step_size=args.step_size,
    )
    _dump_json(payload, args.output)


def cmd_make_manifest(args: argparse.Namespace) -> None:
    sequences = _filter_sequences_by_name(
        load_fasta(args.fasta),
        include_seqids=args.include_seqid,
        exclude_seqids=args.exclude_seqid,
    )
    split_counts = _parse_int_mapping(args.split_count) if args.split_count else None
    if args.ratio:
        ratios = _parse_ratios(args.ratio)
    elif split_counts:
        ratios = {name: float(value) for name, value in split_counts.items()}
    else:
        raise ValueError("You must provide --ratio or --split-count for make-manifest.")
    weights = _load_weights(args.stats_json, args.weight_key)
    if weights is not None and (args.include_seqid or args.exclude_seqid):
        allowed = set(sequences)
        weights = {seqid: weight for seqid, weight in weights.items() if seqid in allowed}
    target_unit_count = args.target_unit_count
    if target_unit_count is None:
        target_unit_count = max(len(ratios) * 4, len(ratios) + 1)
    units = make_split_units(
        sequences,
        block_size=args.block_size,
        min_block_size=args.min_block_size,
        target_unit_count=target_unit_count,
        weights_by_seqid=weights,
    )
    entries = assign_split_manifest(units, ratios=ratios, seed=args.seed, split_count_targets=split_counts)
    payload = {"entries": [entry.__dict__ for entry in entries], "summary": summarize_manifest(entries)}
    if args.output:
        write_manifest(args.output, entries, payload["summary"])
        return
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def cmd_make_genome_manifest(args: argparse.Namespace) -> None:
    specs = _load_genome_spec_payload(args.genome_specs_json)
    split_counts = _parse_int_mapping(args.split_count) if args.split_count else None
    if args.ratio:
        ratios = _parse_ratios(args.ratio)
    elif split_counts:
        ratios = {name: float(value) for name, value in split_counts.items()}
    else:
        raise ValueError("You must provide --ratio or --split-count for make-genome-manifest.")
    units: list[GenomeSplitUnit] = []
    for item in specs:
        cultivar = item.get("cultivar")
        fasta = item.get("fasta")
        gff3 = item.get("gff3")
        if not isinstance(cultivar, str) or not cultivar:
            raise ValueError("Each genome spec must include a non-empty 'cultivar'.")
        if not isinstance(fasta, str) or not fasta:
            raise ValueError(f"Genome spec for cultivar {cultivar!r} is missing 'fasta'.")
        if not isinstance(gff3, str) or not gff3:
            raise ValueError(f"Genome spec for cultivar {cultivar!r} is missing 'gff3'.")
        stats_json = item.get("stats_json")
        if stats_json is not None and not isinstance(stats_json, str):
            raise ValueError(f"Genome spec for cultivar {cultivar!r} has a non-string 'stats_json'.")
        units.append(
            GenomeSplitUnit(
                cultivar=cultivar,
                fasta=fasta,
                gff3=gff3,
                weight=_genome_weight_from_spec(item, args.weight_key),
                stats_json=stats_json,
            )
        )

    entries = assign_genome_split_manifest(
        units,
        ratios=ratios,
        seed=args.seed,
        split_count_targets=split_counts,
    )
    payload = {"entries": [entry.__dict__ for entry in entries], "summary": summarize_genome_manifest(entries)}
    if args.output:
        write_genome_manifest(args.output, entries, payload["summary"])
        return
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def cmd_export_positives(args: argparse.Namespace) -> None:
    sequences, transcripts = _load_single_cultivar_inputs(args.fasta, args.gff3)
    manifest = load_manifest(args.manifest) if args.manifest else None
    if args.task in BINARY_TASKS:
        samples = export_positive_site_samples(
            task_name=args.task,
            transcripts=transcripts,
            sequences=sequences,
            window_size=args.window_size,
            cultivar=args.cultivar,
            eval_axis=args.eval_axis,
            manifest_by_seqid=manifest,
            split_override=args.split_override,
        )
    else:
        samples = export_utr_three_class_samples(
            transcripts=transcripts,
            sequences=sequences,
            window_size=args.window_size,
            boundary_slack=args.boundary_slack,
            step_size=args.step_size,
            cultivar=args.cultivar,
            eval_axis=args.eval_axis,
            manifest_by_seqid=manifest,
            split_override=args.split_override,
        )
    if args.output:
        write_jsonl(args.output, samples)
        return
    for sample in samples:
        print(json.dumps(sample.__dict__, ensure_ascii=False))


def cmd_inspect_hard_negative_capacity(args: argparse.Namespace) -> None:
    by_split = _build_hard_negative_candidates(args)
    if args.task in BINARY_TASKS:
        plan = plan_binary_target(
            by_split,
            eval_axis="hard_negative",
            default_target_per_class=DEFAULT_BINARY_TARGET_PER_CLASS,
            require_hard_negative_subsets=True,
        )
    else:
        plan = plan_multiclass_target(
            by_split,
            eval_axis="hard_negative",
            default_target_per_class=DEFAULT_MULTICLASS_TARGET_PER_CLASS,
        )
    _dump_json(plan.__dict__, args.output)


def cmd_inspect_multi_genome_hard_negative_capacity(args: argparse.Namespace) -> None:
    by_split, _ = _build_multi_genome_hard_negative_candidates(args)
    if args.task in BINARY_TASKS:
        plan = plan_binary_target(
            by_split,
            eval_axis="hard_negative",
            default_target_per_class=DEFAULT_BINARY_TARGET_PER_CLASS,
            require_hard_negative_subsets=True,
        )
    else:
        plan = plan_multiclass_target(
            by_split,
            eval_axis="hard_negative",
            default_target_per_class=DEFAULT_MULTICLASS_TARGET_PER_CLASS,
        )
    _dump_json(plan.__dict__, args.output)


def cmd_inspect_cultivar_capacity(args: argparse.Namespace) -> None:
    by_split = _build_cultivar_candidates(args)
    if args.task in BINARY_TASKS:
        plan = plan_binary_target(
            by_split,
            eval_axis="cultivar_held_out",
            default_target_per_class=DEFAULT_BINARY_TARGET_PER_CLASS,
            require_hard_negative_subsets=False,
        )
    else:
        plan = plan_multiclass_target(
            by_split,
            eval_axis="cultivar_held_out",
            default_target_per_class=DEFAULT_MULTICLASS_TARGET_PER_CLASS,
        )
    _dump_json(plan.__dict__, args.output)


def cmd_inspect_multi_genome_cultivar_capacity(args: argparse.Namespace) -> None:
    by_split, _, _ = _build_multi_genome_cultivar_candidates(args)
    if args.task in BINARY_TASKS:
        plan = plan_binary_target(
            by_split,
            eval_axis="cultivar_held_out",
            default_target_per_class=DEFAULT_BINARY_TARGET_PER_CLASS,
            require_hard_negative_subsets=False,
        )
    else:
        plan = plan_multiclass_target(
            by_split,
            eval_axis="cultivar_held_out",
            default_target_per_class=DEFAULT_MULTICLASS_TARGET_PER_CLASS,
        )
    _dump_json(plan.__dict__, args.output)


def cmd_build_hard_negative_dataset(args: argparse.Namespace) -> None:
    by_split = _build_hard_negative_candidates(args)
    manifest = load_manifest(args.manifest)
    targets_by_split = _targets_from_args(args, is_binary=args.task in BINARY_TASKS)
    if args.task in BINARY_TASKS:
        split_samples, split_stats = sample_hard_negative_binary_splits_to_target(
            by_split,
            target_per_class_by_split=targets_by_split,
            seed=args.seed,
        )
    else:
        split_samples, split_stats = sample_multiclass_splits_to_target_nonoverlap(
            by_split,
            target_per_class_by_split=targets_by_split,
            seed=args.seed,
        )
    split_stats = _attach_split_definition(split_stats, _manifest_entries_by_split(manifest))
    write_split_outputs(args.output_dir, split_samples, split_stats)


def cmd_build_multi_genome_hard_negative_dataset(args: argparse.Namespace) -> None:
    by_split, genome_specs = _build_multi_genome_hard_negative_candidates(args)
    targets_by_split = _targets_from_args(args, is_binary=args.task in BINARY_TASKS)
    if args.task in BINARY_TASKS:
        split_samples, split_stats = sample_hard_negative_binary_splits_to_target(
            by_split,
            target_per_class_by_split=targets_by_split,
            seed=args.seed,
        )
    else:
        split_samples, split_stats = sample_multiclass_splits_to_target_nonoverlap(
            by_split,
            target_per_class_by_split=targets_by_split,
            seed=args.seed,
        )
    split_stats = _attach_split_definition(split_stats, _multi_genome_split_entries_by_split(genome_specs))
    write_split_outputs(args.output_dir, split_samples, split_stats)


def cmd_build_cultivar_dataset(args: argparse.Namespace) -> None:
    by_split = _build_cultivar_candidates(args)
    train_manifest = load_manifest(args.train_manifest)
    test_sequences = load_fasta(args.test_fasta)
    targets_by_split = _targets_from_args(args, is_binary=args.task in BINARY_TASKS)
    if args.task in BINARY_TASKS:
        split_samples, split_stats = sample_cultivar_binary_splits_to_target(
            by_split,
            target_per_class_by_split=targets_by_split,
            seed=args.seed,
        )
    else:
        split_samples, split_stats = sample_cultivar_multiclass_splits_to_target(
            by_split,
            target_per_class_by_split=targets_by_split,
            seed=args.seed,
        )
    split_entries = _manifest_entries_by_split(train_manifest)
    split_entries["test"] = _whole_genome_test_entries(test_sequences, cultivar=args.test_cultivar)
    split_stats = _attach_split_definition(split_stats, split_entries)
    write_split_outputs(args.output_dir, split_samples, split_stats)


def cmd_build_multi_genome_cultivar_dataset(args: argparse.Namespace) -> None:
    by_split, train_specs, test_sequences = _build_multi_genome_cultivar_candidates(args)
    targets_by_split = _targets_from_args(args, is_binary=args.task in BINARY_TASKS)
    if args.task in BINARY_TASKS:
        split_samples, split_stats = sample_cultivar_binary_splits_to_target(
            by_split,
            target_per_class_by_split=targets_by_split,
            seed=args.seed,
        )
    else:
        split_samples, split_stats = sample_cultivar_multiclass_splits_to_target(
            by_split,
            target_per_class_by_split=targets_by_split,
            seed=args.seed,
        )
    source_entries = _multi_genome_split_entries_by_split(train_specs)
    split_entries = {
        "train": source_entries.get("train", []),
        "val": source_entries.get("val", []),
        "test": _whole_genome_test_entries(test_sequences, cultivar=args.test_cultivar),
    }
    split_stats = _attach_split_definition(split_stats, split_entries)
    write_split_outputs(args.output_dir, split_samples, split_stats)


def cmd_write_run_config(args: argparse.Namespace) -> None:
    config = make_run_config(
        model_name=args.model_name,
        model_path=args.model_path,
        tokenizer_path=args.tokenizer_path,
        task_name=args.task,
        eval_axis=args.eval_axis,
        mode=args.mode,
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        window_size=args.window_size,
        seed=args.seed,
    )
    write_run_config(args.config_path, config)


def cmd_emit_manual_run_command(args: argparse.Namespace) -> None:
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    model_name = config["model_name"]
    spec = get_model_spec(model_name)
    python_exe = args.python_exe or "python"
    output_dir = args.output_dir or config["output_dir"]
    model_path = args.model_path or config.get("model_path")
    tokenizer_path = args.tokenizer_path or config.get("tokenizer_path")
    train_bs = args.per_device_train_batch_size or spec.suggested_train_micro_batch
    eval_bs = args.per_device_eval_batch_size or spec.suggested_eval_micro_batch
    precision = args.precision or spec.suggested_precision

    command = (
        f'{python_exe} -m rice_benchmark.manual_runner '
        f'--config "{args.config}" '
        f'--per-device-train-batch-size {train_bs} '
        f'--per-device-eval-batch-size {eval_bs} '
        f'--num-devices {args.num_devices} '
        f'--precision {precision} '
        f'--output-dir "{output_dir}"'
    )
    if model_path:
        command += f' --model-path "{model_path}"'
    if tokenizer_path:
        command += f' --tokenizer-path "{tokenizer_path}"'

    if args.json:
        payload = {
            "model_name": model_name,
            "huggingface_id": spec.huggingface_id,
            "resolved_model_path": model_path,
            "resolved_tokenizer_path": tokenizer_path,
            "suggested_precision": precision,
            "suggested_train_micro_batch": train_bs,
            "suggested_eval_micro_batch": eval_bs,
            "manual_command": command,
        }
        _dump_json(payload, args.output)
        return

    if args.output:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(command + "\n", encoding="utf-8")
        return
    print(command)


def _add_dataset_sampling_args(parser: argparse.ArgumentParser, *, hard_negative: bool) -> None:
    parser.add_argument("--task", required=True, choices=ALL_TASKS)
    parser.add_argument("--window-size", type=int, default=512)
    parser.add_argument("--boundary-slack", type=int, default=16)
    parser.add_argument("--step-size", type=int, default=32)
    parser.add_argument("--standard-stride", type=int, default=32 if hard_negative else 512)
    parser.add_argument("--per-transcript-cap", type=int, default=256)
    if hard_negative:
        parser.add_argument("--min-anchor-distance", type=int, default=32)
        parser.add_argument("--hard-near-distance", type=int, default=128)
        parser.add_argument("--gc-matched-per-transcript-cap", type=int, default=64)
    parser.add_argument("--hard-boundary-distance", type=int, default=64)
    parser.add_argument("--short-region-margin", type=int, default=128)
    parser.add_argument("--seed", type=int, default=13)


def _add_common_dataset_args(
    parser: argparse.ArgumentParser,
    *,
    single_cultivar: bool,
    hard_negative: bool,
) -> None:
    if single_cultivar:
        parser.add_argument("--fasta", required=True)
        parser.add_argument("--gff3", required=True)
        parser.add_argument("--cultivar", required=True)
        parser.add_argument("--manifest", required=True)
    else:
        parser.add_argument("--train-fasta", required=True)
        parser.add_argument("--train-gff3", required=True)
        parser.add_argument("--train-manifest", required=True)
        parser.add_argument("--train-cultivar", required=True)
        parser.add_argument("--test-fasta", required=True)
        parser.add_argument("--test-gff3", required=True)
        parser.add_argument("--test-cultivar", required=True)

    _add_dataset_sampling_args(parser, hard_negative=hard_negative)


def _add_multi_genome_cultivar_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--train-genome-specs-json", required=True)
    parser.add_argument("--test-fasta", required=True)
    parser.add_argument("--test-gff3", required=True)
    parser.add_argument("--test-cultivar", required=True)
    _add_dataset_sampling_args(parser, hard_negative=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rice_benchmark")
    subparsers = parser.add_subparsers(dest="command", required=True)

    stats_parser = subparsers.add_parser(
        "capacity-stats",
        help="Summarize raw positive-site and internal-window capacity from one GFF3 before any split-aware export.",
    )
    stats_parser.add_argument("--gff3", required=True)
    stats_parser.add_argument("--window-size", type=int, default=512)
    stats_parser.add_argument("--boundary-slack", type=int, default=16)
    stats_parser.add_argument("--step-size", type=int, default=32)
    stats_parser.add_argument("--output")
    stats_parser.set_defaults(func=cmd_capacity_stats)

    manifest_parser = subparsers.add_parser(
        "make-manifest",
        help="Build a chromosome/contig/block-aware split manifest from one FASTA and optional capacity weights.",
    )
    manifest_parser.add_argument("--fasta", required=True)
    manifest_parser.add_argument("--ratio", nargs="+")
    manifest_parser.add_argument("--split-count", nargs="+")
    manifest_parser.add_argument("--stats-json")
    manifest_parser.add_argument(
        "--weight-key",
        default="total_events",
        choices=[
            "bp",
            "total_events",
            "splice_donor",
            "splice_acceptor",
            "translation_start",
            "translation_stop",
            "utr5_windows",
            "cds_windows",
            "utr3_windows",
        ],
    )
    manifest_parser.add_argument("--block-size", type=int)
    manifest_parser.add_argument("--min-block-size", type=int, default=1_000_000)
    manifest_parser.add_argument("--target-unit-count", type=int)
    manifest_parser.add_argument("--include-seqid", action="append")
    manifest_parser.add_argument("--exclude-seqid", action="append")
    manifest_parser.add_argument("--seed", type=int, default=13)
    manifest_parser.add_argument("--output")
    manifest_parser.set_defaults(func=cmd_make_manifest)

    genome_manifest_parser = subparsers.add_parser(
        "make-genome-manifest",
        help="Build a whole-genome split manifest from multiple cultivars when train/val/test should be split by genome.",
    )
    genome_manifest_parser.add_argument("--genome-specs-json", required=True)
    genome_manifest_parser.add_argument("--ratio", nargs="+")
    genome_manifest_parser.add_argument("--split-count", nargs="+")
    genome_manifest_parser.add_argument(
        "--weight-key",
        default="total_events",
        choices=[
            "bp",
            "total_events",
            "splice_donor",
            "splice_acceptor",
            "translation_start",
            "translation_stop",
            "utr5_windows",
            "cds_windows",
            "utr3_windows",
        ],
    )
    genome_manifest_parser.add_argument("--seed", type=int, default=13)
    genome_manifest_parser.add_argument("--output")
    genome_manifest_parser.set_defaults(func=cmd_make_genome_manifest)

    positives_parser = subparsers.add_parser(
        "export-positives",
        help="Export positive candidates only. Useful for smoke checks, not for formal benchmark export.",
    )
    positives_parser.add_argument("--fasta", required=True)
    positives_parser.add_argument("--gff3", required=True)
    positives_parser.add_argument("--cultivar", required=True)
    positives_parser.add_argument("--task", required=True, choices=ALL_TASKS)
    positives_parser.add_argument("--eval-axis", required=True, choices=["cultivar_held_out", "hard_negative"])
    positives_parser.add_argument("--manifest")
    positives_parser.add_argument("--split-override")
    positives_parser.add_argument("--window-size", type=int, default=512)
    positives_parser.add_argument("--boundary-slack", type=int, default=16)
    positives_parser.add_argument("--step-size", type=int, default=32)
    positives_parser.add_argument("--output")
    positives_parser.set_defaults(func=cmd_export_positives)

    inspect_hard_parser = subparsers.add_parser(
        "inspect-hard-negative-capacity",
        help="Inspect split-wise feasible target size for formal hard-negative export without writing the final dataset.",
    )
    _add_common_dataset_args(inspect_hard_parser, single_cultivar=True, hard_negative=True)
    inspect_hard_parser.add_argument("--output")
    inspect_hard_parser.set_defaults(func=cmd_inspect_hard_negative_capacity)

    inspect_multi_genome_hard_parser = subparsers.add_parser(
        "inspect-multi-genome-hard-negative-capacity",
        help="Inspect feasible hard-negative export size when multiple genomes each contribute their own chromosome-based train/val/test manifest.",
    )
    inspect_multi_genome_hard_parser.add_argument("--genome-specs-json", required=True)
    inspect_multi_genome_hard_parser.add_argument("--task", required=True, choices=ALL_TASKS)
    inspect_multi_genome_hard_parser.add_argument("--window-size", type=int, default=512)
    inspect_multi_genome_hard_parser.add_argument("--boundary-slack", type=int, default=16)
    inspect_multi_genome_hard_parser.add_argument("--step-size", type=int, default=32)
    inspect_multi_genome_hard_parser.add_argument("--standard-stride", type=int, default=32)
    inspect_multi_genome_hard_parser.add_argument("--min-anchor-distance", type=int, default=32)
    inspect_multi_genome_hard_parser.add_argument("--hard-near-distance", type=int, default=128)
    inspect_multi_genome_hard_parser.add_argument("--per-transcript-cap", type=int, default=256)
    inspect_multi_genome_hard_parser.add_argument("--gc-matched-per-transcript-cap", type=int, default=64)
    inspect_multi_genome_hard_parser.add_argument("--hard-boundary-distance", type=int, default=64)
    inspect_multi_genome_hard_parser.add_argument("--short-region-margin", type=int, default=128)
    inspect_multi_genome_hard_parser.add_argument("--seed", type=int, default=13)
    inspect_multi_genome_hard_parser.add_argument("--output")
    inspect_multi_genome_hard_parser.set_defaults(func=cmd_inspect_multi_genome_hard_negative_capacity)

    inspect_cultivar_parser = subparsers.add_parser(
        "inspect-cultivar-held-out-capacity",
        help="Inspect split-wise feasible target size for formal cultivar-held-out export using two cultivars.",
    )
    _add_common_dataset_args(inspect_cultivar_parser, single_cultivar=False, hard_negative=False)
    inspect_cultivar_parser.add_argument("--output")
    inspect_cultivar_parser.set_defaults(func=cmd_inspect_cultivar_capacity)

    inspect_multi_cultivar_parser = subparsers.add_parser(
        "inspect-multi-genome-cultivar-held-out-capacity",
        help="Inspect held-out capacity using multiple manifest-split train/val genomes and one whole test genome.",
    )
    _add_multi_genome_cultivar_args(inspect_multi_cultivar_parser)
    inspect_multi_cultivar_parser.add_argument("--output")
    inspect_multi_cultivar_parser.set_defaults(func=cmd_inspect_multi_genome_cultivar_capacity)

    build_hard_parser = subparsers.add_parser(
        "build-hard-negative-dataset",
        help="Formally export one hard-negative dataset with an explicit target size per class.",
    )
    _add_common_dataset_args(build_hard_parser, single_cultivar=True, hard_negative=True)
    _add_target_args(build_hard_parser)
    build_hard_parser.add_argument("--output-dir", required=True)
    build_hard_parser.set_defaults(func=cmd_build_hard_negative_dataset)

    build_multi_genome_hard_parser = subparsers.add_parser(
        "build-multi-genome-hard-negative-dataset",
        help="Formally export one hard-negative dataset by combining the same split from multiple per-genome manifests.",
    )
    build_multi_genome_hard_parser.add_argument("--genome-specs-json", required=True)
    build_multi_genome_hard_parser.add_argument("--task", required=True, choices=ALL_TASKS)
    build_multi_genome_hard_parser.add_argument("--window-size", type=int, default=512)
    build_multi_genome_hard_parser.add_argument("--boundary-slack", type=int, default=16)
    build_multi_genome_hard_parser.add_argument("--step-size", type=int, default=32)
    build_multi_genome_hard_parser.add_argument("--standard-stride", type=int, default=32)
    build_multi_genome_hard_parser.add_argument("--min-anchor-distance", type=int, default=32)
    build_multi_genome_hard_parser.add_argument("--hard-near-distance", type=int, default=128)
    build_multi_genome_hard_parser.add_argument("--per-transcript-cap", type=int, default=256)
    build_multi_genome_hard_parser.add_argument("--gc-matched-per-transcript-cap", type=int, default=64)
    build_multi_genome_hard_parser.add_argument("--hard-boundary-distance", type=int, default=64)
    build_multi_genome_hard_parser.add_argument("--short-region-margin", type=int, default=128)
    build_multi_genome_hard_parser.add_argument("--seed", type=int, default=13)
    _add_target_args(build_multi_genome_hard_parser)
    build_multi_genome_hard_parser.add_argument("--output-dir", required=True)
    build_multi_genome_hard_parser.set_defaults(func=cmd_build_multi_genome_hard_negative_dataset)

    build_cultivar_parser = subparsers.add_parser(
        "build-cultivar-held-out-dataset",
        help="Formally export one cultivar-held-out dataset with an explicit target size per class.",
    )
    _add_common_dataset_args(build_cultivar_parser, single_cultivar=False, hard_negative=False)
    _add_target_args(build_cultivar_parser)
    build_cultivar_parser.add_argument("--output-dir", required=True)
    build_cultivar_parser.set_defaults(func=cmd_build_cultivar_dataset)

    build_multi_cultivar_parser = subparsers.add_parser(
        "build-multi-genome-cultivar-held-out-dataset",
        help="Build a coordinate-non-overlapping held-out dataset from multiple train/val genomes and one test genome.",
    )
    _add_multi_genome_cultivar_args(build_multi_cultivar_parser)
    _add_target_args(build_multi_cultivar_parser)
    build_multi_cultivar_parser.add_argument("--output-dir", required=True)
    build_multi_cultivar_parser.set_defaults(func=cmd_build_multi_genome_cultivar_dataset)

    config_parser = subparsers.add_parser(
        "write-run-config",
        help="Materialize the unified benchmark training protocol as a JSON config for one model/task/mode.",
    )
    config_parser.add_argument("--model-name", required=True, choices=MODEL_NAMES)
    config_parser.add_argument("--task", required=True, choices=ALL_TASKS)
    config_parser.add_argument("--eval-axis", required=True, choices=["cultivar_held_out", "hard_negative"])
    config_parser.add_argument("--mode", required=True, choices=[MODE_FROZEN, MODE_FINETUNE])
    config_parser.add_argument("--dataset-dir", required=True)
    config_parser.add_argument("--output-dir", required=True)
    config_parser.add_argument("--window-size", type=int, default=512)
    config_parser.add_argument("--seed", type=int, default=13)
    config_parser.add_argument("--model-path")
    config_parser.add_argument("--tokenizer-path")
    config_parser.add_argument("--config-path", required=True)
    config_parser.set_defaults(func=cmd_write_run_config)

    emit_parser = subparsers.add_parser(
        "emit-manual-run-command",
        help="Emit the exact single-model command you can run manually inside that model's own virtual environment.",
    )
    emit_parser.add_argument("--config", required=True)
    emit_parser.add_argument("--python-exe")
    emit_parser.add_argument("--per-device-train-batch-size", type=int)
    emit_parser.add_argument("--per-device-eval-batch-size", type=int)
    emit_parser.add_argument("--num-devices", type=int, default=1)
    emit_parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"])
    emit_parser.add_argument("--output-dir")
    emit_parser.add_argument("--model-path")
    emit_parser.add_argument("--tokenizer-path")
    emit_parser.add_argument("--json", action="store_true")
    emit_parser.add_argument("--output")
    emit_parser.set_defaults(func=cmd_emit_manual_run_command)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

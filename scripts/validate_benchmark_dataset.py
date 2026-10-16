from __future__ import annotations

import argparse
import json
from bisect import bisect_left, insort
from collections import Counter
from pathlib import Path


BINARY_TASKS = {
    "splice_donor",
    "splice_acceptor",
    "translation_start",
    "translation_stop",
}
MULTICLASS_TASK = "utr_cds_3class"
EXPECTED_SPLITS = ("train", "val", "test")
VALID_BASES = set("ACGT")
REQUIRED_FIELDS = {
    "sample_id",
    "task_name",
    "cultivar",
    "chrom",
    "start",
    "end",
    "strand",
    "sequence",
    "label",
    "split",
    "eval_axis",
    "subset_tag",
    "source_gene_id",
    "source_transcript_id",
}


def parse_int_mapping(items: list[str]) -> dict[str, int]:
    result: dict[str, int] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected name=value, got {item!r}.")
        name, value = item.split("=", 1)
        result[name] = int(value)
    return result


def parse_str_mapping(items: list[str] | None) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Expected name=value, got {item!r}.")
        name, value = item.split("=", 1)
        result[name] = value
    return result


def parse_set_mapping(items: list[str] | None) -> dict[str, set[str]]:
    return {
        split: {value for value in values.split(",") if value}
        for split, values in parse_str_mapping(items).items()
    }


def _expected_labels(task: str) -> tuple[str, ...]:
    if task in BINARY_TASKS:
        return ("positive", "negative")
    if task == MULTICLASS_TASK:
        return ("5UTR", "CDS", "3UTR")
    raise ValueError(f"Unsupported task {task!r}.")


def _validate_subset_tag(record: dict[str, object], *, task: str, eval_axis: str, split: str) -> None:
    label = record["label"]
    subset_tag = record["subset_tag"]
    if task in BINARY_TASKS:
        if label == "positive" and subset_tag != "positive":
            raise ValueError(f"Positive sample {record['sample_id']} has subset_tag={subset_tag!r}.")
        if label == "negative":
            allowed = {"negative_standard"}
            if eval_axis == "hard_negative":
                allowed |= {"negative_pseudo", "negative_gc_matched"}
            if subset_tag not in allowed:
                raise ValueError(f"Negative sample {record['sample_id']} has subset_tag={subset_tag!r}.")
        return

    allowed = {"standard"}
    if eval_axis == "hard_negative" and split == "test":
        allowed |= {"hard_boundary_case", "hard_composition_case"}
    if subset_tag not in allowed:
        raise ValueError(f"Sample {record['sample_id']} has subset_tag={subset_tag!r}.")


def _load_and_validate_split(
    path: Path,
    *,
    split: str,
    task: str,
    eval_axis: str,
    expected_per_class: int,
    window_size: int,
    allowed_cultivars: set[str] | None,
    expected_cultivar: str | None,
    allowed_split_cultivars: set[str] | None,
    require_coordinate_non_overlap: bool,
    intervals_by_locus: dict[tuple[str, str], list[tuple[int, int]]],
) -> dict[str, object]:
    labels = _expected_labels(task)
    label_counts: Counter[str] = Counter()
    subset_counts: Counter[str] = Counter()
    cultivar_counts: Counter[str] = Counter()
    seen_sample_ids: set[str] = set()

    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            missing_fields = REQUIRED_FIELDS - set(record)
            if missing_fields:
                raise ValueError(f"{path}:{line_number} is missing fields: {sorted(missing_fields)}")
            if record["sample_id"] in seen_sample_ids:
                raise ValueError(f"{path}:{line_number} has duplicate sample_id {record['sample_id']!r}.")
            seen_sample_ids.add(record["sample_id"])

            if record["task_name"] != task:
                raise ValueError(f"{path}:{line_number} has task_name={record['task_name']!r}.")
            if record["eval_axis"] != eval_axis:
                raise ValueError(f"{path}:{line_number} has eval_axis={record['eval_axis']!r}.")
            if record["split"] != split:
                raise ValueError(f"{path}:{line_number} has split={record['split']!r}.")
            if record["label"] not in labels:
                raise ValueError(f"{path}:{line_number} has unexpected label={record['label']!r}.")
            if record["strand"] not in {"+", "-"}:
                raise ValueError(f"{path}:{line_number} has invalid strand={record['strand']!r}.")

            sequence = record["sequence"]
            if not isinstance(sequence, str) or len(sequence) != window_size:
                raise ValueError(f"{path}:{line_number} does not contain a {window_size}bp sequence.")
            if not set(sequence).issubset(VALID_BASES):
                raise ValueError(f"{path}:{line_number} contains bases outside A/C/G/T.")
            if record["end"] - record["start"] != window_size:
                raise ValueError(f"{path}:{line_number} coordinates do not span {window_size}bp.")

            cultivar = record["cultivar"]
            if expected_cultivar is not None and cultivar != expected_cultivar:
                raise ValueError(
                    f"{path}:{line_number} has cultivar={cultivar!r}; expected {expected_cultivar!r}."
                )
            if allowed_cultivars is not None and cultivar not in allowed_cultivars:
                raise ValueError(f"{path}:{line_number} has unexpected cultivar={cultivar!r}.")
            if allowed_split_cultivars is not None and cultivar not in allowed_split_cultivars:
                raise ValueError(f"{path}:{line_number} has cultivar={cultivar!r} outside the split source set.")

            if require_coordinate_non_overlap:
                locus = (cultivar, record["chrom"])
                intervals = intervals_by_locus.setdefault(locus, [])
                interval = (record["start"], record["end"])
                position = bisect_left(intervals, interval)
                overlaps_previous = position > 0 and intervals[position - 1][1] > interval[0]
                overlaps_next = position < len(intervals) and intervals[position][0] < interval[1]
                if overlaps_previous or overlaps_next:
                    raise ValueError(f"{path}:{line_number} overlaps another selected sequence region.")
                insort(intervals, interval)

            _validate_subset_tag(record, task=task, eval_axis=eval_axis, split=split)
            label_counts[record["label"]] += 1
            subset_counts[record["subset_tag"]] += 1
            cultivar_counts[cultivar] += 1

    expected_counts = {label: expected_per_class for label in labels}
    if dict(label_counts) != expected_counts:
        raise ValueError(f"{path} label counts are {dict(label_counts)}, expected {expected_counts}.")

    return {
        "sequence_total": sum(label_counts.values()),
        "label_counts": dict(sorted(label_counts.items())),
        "subset_counts": dict(sorted(subset_counts.items())),
        "cultivar_counts": dict(sorted(cultivar_counts.items())),
    }


def validate_dataset(
    dataset_dir: str | Path,
    *,
    task: str,
    eval_axis: str,
    expected_per_class_by_split: dict[str, int],
    window_size: int = 512,
    allowed_cultivars: set[str] | None = None,
    cultivar_by_split: dict[str, str] | None = None,
    allowed_cultivars_by_split: dict[str, set[str]] | None = None,
    require_coordinate_non_overlap: bool = False,
) -> dict[str, object]:
    target = Path(dataset_dir)
    cultivar_by_split = cultivar_by_split or {}
    allowed_cultivars_by_split = allowed_cultivars_by_split or {}
    if set(expected_per_class_by_split) != set(EXPECTED_SPLITS):
        raise ValueError("Expected per-class targets must define train, val, and test exactly.")

    split_summaries: dict[str, object] = {}
    intervals_by_locus: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for split in EXPECTED_SPLITS:
        jsonl_path = target / f"{split}.jsonl"
        stats_path = target / f"stats_{split}.json"
        if not jsonl_path.is_file():
            raise FileNotFoundError(jsonl_path)
        if not stats_path.is_file():
            raise FileNotFoundError(stats_path)

        split_summary = _load_and_validate_split(
            jsonl_path,
            split=split,
            task=task,
            eval_axis=eval_axis,
            expected_per_class=expected_per_class_by_split[split],
            window_size=window_size,
            allowed_cultivars=allowed_cultivars,
            expected_cultivar=cultivar_by_split.get(split),
            allowed_split_cultivars=allowed_cultivars_by_split.get(split),
            require_coordinate_non_overlap=require_coordinate_non_overlap,
            intervals_by_locus=intervals_by_locus,
        )
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        if stats.get("requested_target_per_class") != expected_per_class_by_split[split]:
            raise ValueError(f"{stats_path} has an incorrect requested_target_per_class.")
        if stats.get("after", {}).get("label_counts") != split_summary["label_counts"]:
            raise ValueError(f"{stats_path} label counts do not match {jsonl_path}.")
        if stats.get("after", {}).get("total_samples") != split_summary["sequence_total"]:
            raise ValueError(f"{stats_path} total_samples does not match {jsonl_path}.")
        split_summaries[split] = split_summary

    return {
        "dataset_dir": str(target.resolve()),
        "task_name": task,
        "eval_axis": eval_axis,
        "window_size": window_size,
        "expected_per_class_by_split": expected_per_class_by_split,
        "coordinate_non_overlap_required": require_coordinate_non_overlap,
        "sequence_total": sum(item["sequence_total"] for item in split_summaries.values()),
        "splits": split_summaries,
        "status": "valid",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate a formally exported Rice Benchmark dataset.")
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--task", required=True, choices=sorted(BINARY_TASKS | {MULTICLASS_TASK}))
    parser.add_argument("--eval-axis", required=True, choices=["hard_negative", "cultivar_held_out"])
    parser.add_argument("--expected-per-class", nargs="+", required=True, metavar="SPLIT=COUNT")
    parser.add_argument("--window-size", type=int, default=512)
    parser.add_argument("--allowed-cultivar", action="append")
    parser.add_argument("--cultivar-by-split", nargs="+", metavar="SPLIT=CULTIVAR")
    parser.add_argument("--allowed-cultivars-by-split", nargs="+", metavar="SPLIT=A,B")
    parser.add_argument("--require-coordinate-non-overlap", action="store_true")
    parser.add_argument("--output")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = validate_dataset(
        args.dataset_dir,
        task=args.task,
        eval_axis=args.eval_axis,
        expected_per_class_by_split=parse_int_mapping(args.expected_per_class),
        window_size=args.window_size,
        allowed_cultivars=set(args.allowed_cultivar) if args.allowed_cultivar else None,
        cultivar_by_split=parse_str_mapping(args.cultivar_by_split),
        allowed_cultivars_by_split=parse_set_mapping(args.allowed_cultivars_by_split),
        require_coordinate_non_overlap=args.require_coordinate_non_overlap,
    )
    output = Path(args.output) if args.output else Path(args.dataset_dir) / "validation_summary.json"
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

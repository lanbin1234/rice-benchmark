from __future__ import annotations

import json
import random
from bisect import bisect_left, insort
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from .fasta import extract_window
from .schemas import Interval, SequenceRecord, SiteRecord, SplitManifestEntry, TranscriptModel
from .tasks import (
    TASK_ACCEPTOR,
    TASK_DONOR,
    TASK_TIS,
    TASK_TTS,
    TASK_UTR3WAY,
    derive_splice_sites,
    derive_translation_sites,
)

VALID_BASES = {"A", "C", "G", "T"}

NEGATIVE_STANDARD = "negative_standard"
NEGATIVE_PSEUDO = "negative_pseudo"
NEGATIVE_GC_MATCHED = "negative_gc_matched"
HARD_BOUNDARY_CASE = "hard_boundary_case"
HARD_COMPOSITION_CASE = "hard_composition_case"
STANDARD_CASE = "standard"

POSITIVE_LABEL = "positive"
NEGATIVE_LABEL = "negative"

BINARY_HARD_NEGATIVE_TAGS = [
    NEGATIVE_STANDARD,
    NEGATIVE_PSEUDO,
    NEGATIVE_GC_MATCHED,
]
MULTICLASS_LABELS = ["5UTR", "CDS", "3UTR"]

DEFAULT_BINARY_TARGET_PER_CLASS = 20_000
DEFAULT_MULTICLASS_TARGET_PER_CLASS = 10_000
DEFAULT_BINARY_TARGET_PER_CLASS_BY_SPLIT = {
    "train": 16_000,
    "val": 2_000,
    "test": 2_000,
}
DEFAULT_MULTICLASS_TARGET_PER_CLASS_BY_SPLIT = {
    "train": 8_000,
    "val": 1_000,
    "test": 1_000,
}


@dataclass(frozen=True)
class SampleRecord:
    sample_id: str
    task_name: str
    cultivar: str
    chrom: str
    start: int
    end: int
    strand: str
    sequence: str
    label: str
    split: str
    eval_axis: str
    subset_tag: str
    source_gene_id: str | None
    source_transcript_id: str | None


@dataclass(frozen=True)
class TargetPlan:
    task_name: str
    eval_axis: str
    default_target_per_class: int
    recommended_target_per_class: int
    limiting_split: str
    per_split_capacity: dict[str, dict[str, object]]
    required_target_per_class_by_split: dict[str, int]
    meets_required_target_by_split: dict[str, bool]
    all_required_targets_met: bool


def _is_valid_sequence(sequence: str) -> bool:
    return set(sequence).issubset(VALID_BASES)


def _gc_fraction(sequence: str) -> float:
    if not sequence:
        return 0.0
    gc_count = sequence.count("G") + sequence.count("C")
    return gc_count / len(sequence)


def _resolve_split(
    manifest_by_seqid: dict[str, list[SplitManifestEntry]] | None,
    seqid: str,
    start: int,
    end: int,
    *,
    split_override: str | None,
) -> str:
    if split_override is not None:
        return split_override
    if manifest_by_seqid is None:
        return "unassigned"
    for entry in manifest_by_seqid.get(seqid, []):
        if start >= entry.start and end <= entry.end:
            return entry.split
    return "unassigned"


def _site_to_window(
    site: SiteRecord,
    *,
    window_size: int,
    sequence_length: int,
) -> tuple[int, int] | None:
    midpoint = site.midpoint()
    start = midpoint - (window_size // 2)
    end = start + window_size
    if start < 0 or end > sequence_length:
        return None
    return start, end


def _iter_region_windows(
    intervals: list[Interval],
    *,
    window_size: int,
    boundary_slack: int,
    step_size: int,
) -> list[tuple[int, int]]:
    windows: list[tuple[int, int]] = []
    for interval in sorted(intervals, key=lambda item: (item.start, item.end)):
        usable_start = interval.start + boundary_slack
        usable_end = interval.end - boundary_slack
        if usable_end - usable_start < window_size:
            continue
        max_start = usable_end - window_size
        for start in range(usable_start, max_start + 1, step_size):
            windows.append((start, start + window_size))
        if windows and windows[-1][0] != max_start:
            windows.append((max_start, max_start + window_size))
    return windows


def _iter_unique_intervals(intervals: list[Interval]) -> list[Interval]:
    ordered = sorted(intervals, key=lambda item: (item.start, item.end))
    unique: list[Interval] = []
    seen: set[tuple[int, int]] = set()
    for interval in ordered:
        key = (interval.start, interval.end)
        if key in seen:
            continue
        unique.append(interval)
        seen.add(key)
    return unique


def _region_total_length(intervals: list[Interval]) -> int:
    return sum(interval.end - interval.start for interval in _iter_unique_intervals(intervals))


def _window_near_region_boundary(
    start: int,
    end: int,
    intervals: list[Interval],
    hard_boundary_distance: int,
) -> bool:
    for interval in _iter_unique_intervals(intervals):
        if start >= interval.start and end <= interval.end:
            left_gap = start - interval.start
            right_gap = interval.end - end
            return left_gap <= hard_boundary_distance or right_gap <= hard_boundary_distance
    return False


def _transcript_bounds(transcript: TranscriptModel) -> tuple[int, int] | None:
    intervals = transcript.exons or transcript.cds_parts or transcript.utr5_parts or transcript.utr3_parts
    if not intervals:
        return None
    return min(item.start for item in intervals), max(item.end for item in intervals)


def _distance_to_nearest_anchor(position: int, anchors: list[int]) -> int:
    if not anchors:
        return 10**9
    return min(abs(position - anchor) for anchor in anchors)


def _task_sites_for_transcript(task_name: str, transcript: TranscriptModel) -> list[SiteRecord]:
    if task_name == TASK_DONOR:
        return derive_splice_sites(transcript)[0]
    if task_name == TASK_ACCEPTOR:
        return derive_splice_sites(transcript)[1]
    if task_name == TASK_TIS:
        site = derive_translation_sites(transcript)[0]
        return [site] if site else []
    if task_name == TASK_TTS:
        site = derive_translation_sites(transcript)[1]
        return [site] if site else []
    raise ValueError(f"Unsupported binary task {task_name!r}.")


def _interval_list_overlaps(intervals: list[tuple[int, int]], start: int, end: int) -> bool:
    index = bisect_left(intervals, (start, end))
    if index > 0 and intervals[index - 1][1] > start:
        return True
    return index < len(intervals) and intervals[index][0] < end


class _CoordinateRegistry:
    def __init__(self) -> None:
        self._by_locus: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)

    def overlaps(self, sample: SampleRecord) -> bool:
        intervals = self._by_locus[(sample.cultivar, sample.chrom)]
        return _interval_list_overlaps(intervals, sample.start, sample.end)

    def add(self, sample: SampleRecord) -> None:
        insort(self._by_locus[(sample.cultivar, sample.chrom)], (sample.start, sample.end))


def _sample_without_replacement(
    records: list[SampleRecord],
    limit: int,
    *,
    rng: random.Random,
) -> list[SampleRecord]:
    if limit <= 0:
        return []
    if len(records) < limit:
        raise ValueError(f"Requested {limit} samples, but only {len(records)} are available.")
    if len(records) == limit:
        return list(records)
    ordered = list(records)
    rng.shuffle(ordered)
    return ordered[:limit]


def load_manifest(path: str | Path) -> dict[str, list[SplitManifestEntry]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    result: dict[str, list[SplitManifestEntry]] = {}
    for item in payload.get("entries", []):
        entry = SplitManifestEntry(**item)
        result.setdefault(entry.seqid, []).append(entry)
    for seqid in result:
        result[seqid].sort(key=lambda item: (item.start, item.end))
    return result


def export_positive_site_samples(
    *,
    task_name: str,
    transcripts: dict[str, TranscriptModel],
    sequences: dict[str, SequenceRecord],
    window_size: int,
    cultivar: str,
    eval_axis: str,
    manifest_by_seqid: dict[str, list[SplitManifestEntry]] | None = None,
    split_override: str | None = None,
) -> list[SampleRecord]:
    samples: list[SampleRecord] = []

    for transcript in transcripts.values():
        sites: list[SiteRecord] = []
        if task_name == TASK_DONOR:
            sites = derive_splice_sites(transcript)[0]
        elif task_name == TASK_ACCEPTOR:
            sites = derive_splice_sites(transcript)[1]
        elif task_name == TASK_TIS:
            start_site = derive_translation_sites(transcript)[0]
            sites = [start_site] if start_site else []
        elif task_name == TASK_TTS:
            stop_site = derive_translation_sites(transcript)[1]
            sites = [stop_site] if stop_site else []
        else:
            raise ValueError(f"Unsupported site task {task_name!r}.")

        sequence_record = sequences[transcript.seqid]
        for index, site in enumerate(sites, start=1):
            window = _site_to_window(site, window_size=window_size, sequence_length=sequence_record.length)
            if window is None:
                continue
            start, end = window
            sequence = extract_window(sequences, transcript.seqid, start, end, transcript.strand)
            if not _is_valid_sequence(sequence):
                continue
            split = _resolve_split(
                manifest_by_seqid,
                transcript.seqid,
                start,
                end,
                split_override=split_override,
            )
            if split == "unassigned":
                continue
            samples.append(
                SampleRecord(
                    sample_id=f"{cultivar}:{task_name}:{transcript.transcript_id}:{index}:{start}-{end}",
                    task_name=task_name,
                    cultivar=cultivar,
                    chrom=transcript.seqid,
                    start=start,
                    end=end,
                    strand=transcript.strand,
                    sequence=sequence,
                    label=POSITIVE_LABEL,
                    split=split,
                    eval_axis=eval_axis,
                    subset_tag="positive",
                    source_gene_id=transcript.gene_id,
                    source_transcript_id=transcript.transcript_id,
                )
            )
    return samples


def export_utr_three_class_samples(
    *,
    transcripts: dict[str, TranscriptModel],
    sequences: dict[str, SequenceRecord],
    window_size: int,
    boundary_slack: int,
    step_size: int,
    cultivar: str,
    eval_axis: str,
    manifest_by_seqid: dict[str, list[SplitManifestEntry]] | None = None,
    split_override: str | None = None,
    annotate_hard_cases: bool = False,
    hard_boundary_distance: int = 64,
    short_region_margin: int = 128,
    ambiguous_gc_low: float = 0.45,
    ambiguous_gc_high: float = 0.55,
) -> list[SampleRecord]:
    samples: list[SampleRecord] = []
    label_to_intervals = {
        "5UTR": "utr5_parts",
        "CDS": "cds_parts",
        "3UTR": "utr3_parts",
    }

    for transcript in transcripts.values():
        for label, field_name in label_to_intervals.items():
            intervals = getattr(transcript, field_name)
            region_total_length = _region_total_length(intervals)
            windows = _iter_region_windows(
                intervals,
                window_size=window_size,
                boundary_slack=boundary_slack,
                step_size=step_size,
            )
            for index, (start, end) in enumerate(windows, start=1):
                sequence = extract_window(sequences, transcript.seqid, start, end, transcript.strand)
                if not _is_valid_sequence(sequence):
                    continue
                split = _resolve_split(
                    manifest_by_seqid,
                    transcript.seqid,
                    start,
                    end,
                    split_override=split_override,
                )
                if split == "unassigned":
                    continue
                subset_tag = STANDARD_CASE
                if annotate_hard_cases:
                    if _window_near_region_boundary(start, end, intervals, hard_boundary_distance):
                        subset_tag = HARD_BOUNDARY_CASE
                    else:
                        gc_fraction = _gc_fraction(sequence)
                        is_short_region = region_total_length <= window_size + short_region_margin
                        is_ambiguous_gc = ambiguous_gc_low <= gc_fraction <= ambiguous_gc_high
                        if is_short_region or is_ambiguous_gc:
                            subset_tag = HARD_COMPOSITION_CASE
                samples.append(
                    SampleRecord(
                        sample_id=f"{cultivar}:{TASK_UTR3WAY}:{label}:{transcript.transcript_id}:{index}:{start}-{end}",
                        task_name=TASK_UTR3WAY,
                        cultivar=cultivar,
                        chrom=transcript.seqid,
                        start=start,
                        end=end,
                        strand=transcript.strand,
                        sequence=sequence,
                        label=label,
                        split=split,
                        eval_axis=eval_axis,
                        subset_tag=subset_tag,
                        source_gene_id=transcript.gene_id,
                        source_transcript_id=transcript.transcript_id,
                    )
                )
    return samples


def _make_site_sample(
    *,
    task_name: str,
    transcript: TranscriptModel,
    sequences: dict[str, SequenceRecord],
    cultivar: str,
    eval_axis: str,
    subset_tag: str,
    sample_index: int,
    anchor_start: int,
    anchor_end: int,
    window_size: int,
    manifest_by_seqid: dict[str, list[SplitManifestEntry]] | None,
    split_override: str | None,
) -> SampleRecord | None:
    sequence_record = sequences[transcript.seqid]
    window = _site_to_window(
        SiteRecord(
            task_name=task_name,
            seqid=transcript.seqid,
            anchor_start=anchor_start,
            anchor_end=anchor_end,
            strand=transcript.strand,
            transcript_id=transcript.transcript_id,
            gene_id=transcript.gene_id,
        ),
        window_size=window_size,
        sequence_length=sequence_record.length,
    )
    if window is None:
        return None
    start, end = window
    sequence = extract_window(sequences, transcript.seqid, start, end, transcript.strand)
    if not _is_valid_sequence(sequence):
        return None
    split = _resolve_split(
        manifest_by_seqid,
        transcript.seqid,
        start,
        end,
        split_override=split_override,
    )
    if split == "unassigned":
        return None
    return SampleRecord(
        sample_id=f"{cultivar}:{task_name}:{subset_tag}:{transcript.transcript_id}:{sample_index}:{start}-{end}",
        task_name=task_name,
        cultivar=cultivar,
        chrom=transcript.seqid,
        start=start,
        end=end,
        strand=transcript.strand,
        sequence=sequence,
        label=NEGATIVE_LABEL,
        split=split,
        eval_axis=eval_axis,
        subset_tag=subset_tag,
        source_gene_id=transcript.gene_id,
        source_transcript_id=transcript.transcript_id,
    )


def _pick_gc_matched_samples(
    positives: list[SampleRecord],
    candidates: list[SampleRecord],
    *,
    limit: int,
    seed: int,
) -> list[SampleRecord]:
    if limit <= 0 or not positives or not candidates:
        return []
    rng = random.Random(seed)
    positive_gc = [_gc_fraction(sample.sequence) for sample in positives]

    def candidate_score(sample: SampleRecord) -> tuple[float, float]:
        sample_gc = _gc_fraction(sample.sequence)
        return (min(abs(sample_gc - value) for value in positive_gc), rng.random())

    ordered = sorted(candidates, key=candidate_score)
    return ordered[:limit]


def export_negative_site_samples(
    *,
    task_name: str,
    transcripts: dict[str, TranscriptModel],
    sequences: dict[str, SequenceRecord],
    positives: list[SampleRecord],
    window_size: int,
    cultivar: str,
    eval_axis: str,
    manifest_by_seqid: dict[str, list[SplitManifestEntry]] | None = None,
    split_override: str | None = None,
    standard_stride: int = 32,
    min_anchor_distance: int = 32,
    hard_near_distance: int = 128,
    per_transcript_cap: int = 256,
    gc_matched_per_transcript_cap: int = 64,
    seed: int = 13,
) -> list[SampleRecord]:
    positives_by_transcript: dict[str, list[SampleRecord]] = defaultdict(list)
    for sample in positives:
        if sample.source_transcript_id is not None:
            positives_by_transcript[sample.source_transcript_id].append(sample)

    if task_name == TASK_DONOR:
        pseudo_motifs = {"GT", "GC"}
        motif_len = 2
    elif task_name == TASK_ACCEPTOR:
        pseudo_motifs = {"AG"}
        motif_len = 2
    elif task_name == TASK_TIS:
        pseudo_motifs = {"ATG"}
        motif_len = 3
    elif task_name == TASK_TTS:
        pseudo_motifs = {"TAA", "TAG", "TGA"}
        motif_len = 3
    else:
        raise ValueError(f"Unsupported binary task {task_name!r}.")

    all_negatives: list[SampleRecord] = []
    base_rng = random.Random(seed)

    for transcript in transcripts.values():
        bounds = _transcript_bounds(transcript)
        if bounds is None:
            continue
        span_start, span_end = bounds
        if span_end - span_start < motif_len:
            continue

        transcript_positives = positives_by_transcript.get(transcript.transcript_id, [])
        positive_anchor_starts = [sample.start + (window_size // 2) for sample in transcript_positives]
        if not positive_anchor_starts:
            if task_name == TASK_DONOR:
                positive_anchor_starts = [site.anchor_start for site in derive_splice_sites(transcript)[0]]
            elif task_name == TASK_ACCEPTOR:
                positive_anchor_starts = [site.anchor_start for site in derive_splice_sites(transcript)[1]]
            elif task_name == TASK_TIS:
                site = derive_translation_sites(transcript)[0]
                positive_anchor_starts = [site.anchor_start] if site else []
            else:
                site = derive_translation_sites(transcript)[1]
                positive_anchor_starts = [site.anchor_start] if site else []

        standard_pool: list[SampleRecord] = []
        pseudo_pool: list[SampleRecord] = []
        sample_index = 0

        for position in range(span_start, span_end - motif_len + 1, standard_stride):
            distance = _distance_to_nearest_anchor(position, positive_anchor_starts)
            if distance < min_anchor_distance:
                continue
            motif = extract_window(sequences, transcript.seqid, position, position + motif_len, transcript.strand)
            if not _is_valid_sequence(motif):
                continue

            if task_name in {TASK_DONOR, TASK_ACCEPTOR}:
                subset_tag = NEGATIVE_PSEUDO if motif in pseudo_motifs else NEGATIVE_STANDARD
            else:
                if motif not in pseudo_motifs:
                    continue
                subset_tag = NEGATIVE_PSEUDO if distance <= hard_near_distance else NEGATIVE_STANDARD

            sample_index += 1
            sample = _make_site_sample(
                task_name=task_name,
                transcript=transcript,
                sequences=sequences,
                cultivar=cultivar,
                eval_axis=eval_axis,
                subset_tag=subset_tag,
                sample_index=sample_index,
                anchor_start=position,
                anchor_end=position + motif_len,
                window_size=window_size,
                manifest_by_seqid=manifest_by_seqid,
                split_override=split_override,
            )
            if sample is None:
                continue
            if subset_tag == NEGATIVE_PSEUDO:
                pseudo_pool.append(sample)
            else:
                standard_pool.append(sample)

        transcript_rng = random.Random(base_rng.randint(0, 10**9))
        pseudo_selected = _sample_without_replacement(
            pseudo_pool,
            min(per_transcript_cap, len(pseudo_pool)),
            rng=transcript_rng,
        )
        gc_limit = min(gc_matched_per_transcript_cap, len(standard_pool) // 2)
        gc_selected = _pick_gc_matched_samples(
            transcript_positives,
            standard_pool,
            limit=gc_limit,
            seed=base_rng.randint(0, 10**9),
        )
        gc_selected_ids = {sample.sample_id for sample in gc_selected}
        standard_pool_remaining = [sample for sample in standard_pool if sample.sample_id not in gc_selected_ids]
        standard_selected = _sample_without_replacement(
            standard_pool_remaining,
            min(per_transcript_cap, len(standard_pool_remaining)),
            rng=transcript_rng,
        )
        gc_selected = [
            SampleRecord(
                sample_id=sample.sample_id.replace(NEGATIVE_STANDARD, NEGATIVE_GC_MATCHED),
                task_name=sample.task_name,
                cultivar=sample.cultivar,
                chrom=sample.chrom,
                start=sample.start,
                end=sample.end,
                strand=sample.strand,
                sequence=sample.sequence,
                label=sample.label,
                split=sample.split,
                eval_axis=sample.eval_axis,
                subset_tag=NEGATIVE_GC_MATCHED,
                source_gene_id=sample.source_gene_id,
                source_transcript_id=sample.source_transcript_id,
            )
            for sample in gc_selected
        ]

        all_negatives.extend(standard_selected)
        all_negatives.extend(pseudo_selected)
        all_negatives.extend(gc_selected)

    return all_negatives


def _translation_motif_positions(
    transcript: TranscriptModel,
    sequences: dict[str, SequenceRecord],
    *,
    span_start: int,
    span_end: int,
    motifs: set[str],
) -> list[int]:
    genomic = sequences[transcript.seqid].sequence[span_start:span_end]
    oriented = genomic if transcript.strand == "+" else extract_window(
        sequences,
        transcript.seqid,
        span_start,
        span_end,
        transcript.strand,
    )
    motif_length = len(next(iter(motifs)))
    positions: set[int] = set()
    for motif in motifs:
        offset = oriented.find(motif)
        while offset >= 0:
            if transcript.strand == "+":
                positions.add(span_start + offset)
            else:
                positions.add(span_end - offset - motif_length)
            offset = oriented.find(motif, offset + 1)
    return sorted(positions)


def export_cultivar_standard_negative_site_samples(
    *,
    task_name: str,
    transcripts: dict[str, TranscriptModel],
    sequences: dict[str, SequenceRecord],
    window_size: int,
    cultivar: str,
    manifest_by_seqid: dict[str, list[SplitManifestEntry]] | None = None,
    split_override: str | None = None,
    standard_stride: int = 512,
    per_transcript_cap: int = 256,
    seed: int = 13,
) -> list[SampleRecord]:
    """Build ordinary held-out negatives without hard-negative tagging or distance thresholds."""
    if standard_stride < 1:
        raise ValueError("standard_stride must be at least 1.")

    if task_name == TASK_DONOR:
        excluded_motifs = {"GT", "GC"}
        candidate_motifs: set[str] | None = None
        motif_len = 2
    elif task_name == TASK_ACCEPTOR:
        excluded_motifs = {"AG"}
        candidate_motifs = None
        motif_len = 2
    elif task_name == TASK_TIS:
        excluded_motifs = set()
        candidate_motifs = {"ATG"}
        motif_len = 3
    elif task_name == TASK_TTS:
        excluded_motifs = set()
        candidate_motifs = {"TAA", "TAG", "TGA"}
        motif_len = 3
    else:
        raise ValueError(f"Unsupported binary task {task_name!r}.")

    true_windows_by_seqid: dict[str, list[tuple[int, int]]] = defaultdict(list)
    seen_true_windows: dict[str, set[tuple[int, int]]] = defaultdict(set)
    for transcript in transcripts.values():
        sequence_record = sequences.get(transcript.seqid)
        if sequence_record is None:
            continue
        for site in _task_sites_for_transcript(task_name, transcript):
            window = _site_to_window(site, window_size=window_size, sequence_length=sequence_record.length)
            if window is not None:
                seen_true_windows[transcript.seqid].add(window)
    for seqid, windows in seen_true_windows.items():
        true_windows_by_seqid[seqid] = sorted(windows)

    all_negatives: list[SampleRecord] = []
    seen_candidate_windows: set[tuple[str, int, int]] = set()
    base_rng = random.Random(seed)
    for transcript in transcripts.values():
        bounds = _transcript_bounds(transcript)
        if bounds is None or transcript.seqid not in sequences:
            continue
        span_start, span_end = bounds
        if span_end - span_start < motif_len:
            continue

        if candidate_motifs is None:
            positions = range(span_start, span_end - motif_len + 1, standard_stride)
        else:
            positions = _translation_motif_positions(
                transcript,
                sequences,
                span_start=span_start,
                span_end=span_end,
                motifs=candidate_motifs,
            )

        transcript_pool: list[SampleRecord] = []
        for sample_index, position in enumerate(positions, start=1):
            motif = extract_window(
                sequences,
                transcript.seqid,
                position,
                position + motif_len,
                transcript.strand,
            )
            if motif in excluded_motifs or not _is_valid_sequence(motif):
                continue
            sample = _make_site_sample(
                task_name=task_name,
                transcript=transcript,
                sequences=sequences,
                cultivar=cultivar,
                eval_axis="cultivar_held_out",
                subset_tag=NEGATIVE_STANDARD,
                sample_index=sample_index,
                anchor_start=position,
                anchor_end=position + motif_len,
                window_size=window_size,
                manifest_by_seqid=manifest_by_seqid,
                split_override=split_override,
            )
            if sample is None:
                continue
            coordinate = (sample.chrom, sample.start, sample.end)
            if coordinate in seen_candidate_windows:
                continue
            if _interval_list_overlaps(
                true_windows_by_seqid.get(sample.chrom, []),
                sample.start,
                sample.end,
            ):
                continue
            seen_candidate_windows.add(coordinate)
            transcript_pool.append(sample)

        transcript_rng = random.Random(base_rng.randint(0, 10**9))
        transcript_rng.shuffle(transcript_pool)
        all_negatives.extend(transcript_pool[:per_transcript_cap])

    return all_negatives


def build_cultivar_binary_site_dataset(
    *,
    task_name: str,
    transcripts: dict[str, TranscriptModel],
    sequences: dict[str, SequenceRecord],
    window_size: int,
    cultivar: str,
    manifest_by_seqid: dict[str, list[SplitManifestEntry]] | None,
    split_override: str | None,
    seed: int = 13,
    standard_stride: int = 512,
    per_transcript_cap: int = 256,
) -> list[SampleRecord]:
    positives = export_positive_site_samples(
        task_name=task_name,
        transcripts=transcripts,
        sequences=sequences,
        window_size=window_size,
        cultivar=cultivar,
        eval_axis="cultivar_held_out",
        manifest_by_seqid=manifest_by_seqid,
        split_override=split_override,
    )
    negatives = export_cultivar_standard_negative_site_samples(
        task_name=task_name,
        transcripts=transcripts,
        sequences=sequences,
        window_size=window_size,
        cultivar=cultivar,
        manifest_by_seqid=manifest_by_seqid,
        split_override=split_override,
        standard_stride=standard_stride,
        per_transcript_cap=per_transcript_cap,
        seed=seed,
    )
    return positives + negatives


def build_binary_site_dataset(
    *,
    task_name: str,
    transcripts: dict[str, TranscriptModel],
    sequences: dict[str, SequenceRecord],
    window_size: int,
    cultivar: str,
    eval_axis: str,
    manifest_by_seqid: dict[str, list[SplitManifestEntry]] | None,
    split_override: str | None,
    include_hard_negatives: bool,
    seed: int = 13,
    standard_stride: int = 32,
    min_anchor_distance: int = 32,
    hard_near_distance: int = 128,
    per_transcript_cap: int = 256,
    gc_matched_per_transcript_cap: int = 64,
) -> list[SampleRecord]:
    positives = export_positive_site_samples(
        task_name=task_name,
        transcripts=transcripts,
        sequences=sequences,
        window_size=window_size,
        cultivar=cultivar,
        eval_axis=eval_axis,
        manifest_by_seqid=manifest_by_seqid,
        split_override=split_override,
    )
    negatives = export_negative_site_samples(
        task_name=task_name,
        transcripts=transcripts,
        sequences=sequences,
        positives=positives,
        window_size=window_size,
        cultivar=cultivar,
        eval_axis=eval_axis,
        manifest_by_seqid=manifest_by_seqid,
        split_override=split_override,
        standard_stride=standard_stride,
        min_anchor_distance=min_anchor_distance,
        hard_near_distance=hard_near_distance,
        per_transcript_cap=per_transcript_cap,
        gc_matched_per_transcript_cap=gc_matched_per_transcript_cap,
        seed=seed,
    )
    if not include_hard_negatives:
        negatives = [sample for sample in negatives if sample.subset_tag == NEGATIVE_STANDARD]
    return positives + negatives


def build_utr_three_class_dataset(
    *,
    transcripts: dict[str, TranscriptModel],
    sequences: dict[str, SequenceRecord],
    window_size: int,
    boundary_slack: int,
    step_size: int,
    cultivar: str,
    eval_axis: str,
    manifest_by_seqid: dict[str, list[SplitManifestEntry]] | None,
    split_override: str | None,
    include_hard_cases: bool,
    hard_boundary_distance: int = 64,
    short_region_margin: int = 128,
) -> list[SampleRecord]:
    samples = export_utr_three_class_samples(
        transcripts=transcripts,
        sequences=sequences,
        window_size=window_size,
        boundary_slack=boundary_slack,
        step_size=step_size,
        cultivar=cultivar,
        eval_axis=eval_axis,
        manifest_by_seqid=manifest_by_seqid,
        split_override=split_override,
        annotate_hard_cases=include_hard_cases,
        hard_boundary_distance=hard_boundary_distance,
        short_region_margin=short_region_margin,
    )
    if not include_hard_cases:
        return samples
    return [sample for sample in samples if sample.split == "test" or sample.subset_tag == STANDARD_CASE]


def group_samples_by_split(samples: list[SampleRecord]) -> dict[str, list[SampleRecord]]:
    by_split: dict[str, list[SampleRecord]] = defaultdict(list)
    for sample in samples:
        by_split[sample.split].append(sample)
    return dict(by_split)


def _summarize_records(samples: list[SampleRecord]) -> dict[str, object]:
    label_counts = Counter(sample.label for sample in samples)
    subset_counts = Counter(sample.subset_tag for sample in samples)
    return {
        "total_samples": len(samples),
        "label_counts": dict(sorted(label_counts.items())),
        "subset_counts": dict(sorted(subset_counts.items())),
    }


def _binary_split_capacity(
    samples: list[SampleRecord],
    *,
    require_hard_negative_subsets: bool,
) -> dict[str, object]:
    positives = [sample for sample in samples if sample.label == POSITIVE_LABEL]
    negatives_by_tag: dict[str, list[SampleRecord]] = defaultdict(list)
    for sample in samples:
        if sample.label == NEGATIVE_LABEL:
            negatives_by_tag[sample.subset_tag].append(sample)

    if require_hard_negative_subsets:
        per_subset = {tag: len(negatives_by_tag.get(tag, [])) for tag in BINARY_HARD_NEGATIVE_TAGS}
        feasible_negative_total = sum(per_subset.values())
        feasible_target = min(len(positives), feasible_negative_total)
        return {
            "positive_count": len(positives),
            "negative_subset_counts": per_subset,
            "negative_total_count": feasible_negative_total,
            "feasible_target_per_class": feasible_target,
        }

    standard_count = len(negatives_by_tag.get(NEGATIVE_STANDARD, []))
    feasible_target = min(len(positives), standard_count)
    return {
        "positive_count": len(positives),
        "negative_subset_counts": {NEGATIVE_STANDARD: standard_count},
        "negative_total_count": standard_count,
        "feasible_target_per_class": feasible_target,
    }


def _multiclass_split_capacity(samples: list[SampleRecord]) -> dict[str, object]:
    counts = {label: 0 for label in MULTICLASS_LABELS}
    for sample in samples:
        counts[sample.label] = counts.get(sample.label, 0) + 1
    feasible_target = min(counts.values()) if counts else 0
    return {
        "class_counts": counts,
        "feasible_target_per_class": feasible_target,
    }


def plan_binary_target(
    samples_by_split: dict[str, list[SampleRecord]],
    *,
    eval_axis: str,
    default_target_per_class: int = DEFAULT_BINARY_TARGET_PER_CLASS,
    require_hard_negative_subsets: bool,
    required_targets_by_split: dict[str, int] | None = None,
) -> TargetPlan:
    required_targets = dict(required_targets_by_split or DEFAULT_BINARY_TARGET_PER_CLASS_BY_SPLIT)
    per_split_capacity: dict[str, dict[str, object]] = {}
    meets_required: dict[str, bool] = {}
    limiting_split = ""
    recommended = default_target_per_class
    for split, samples in sorted(samples_by_split.items()):
        payload = _binary_split_capacity(samples, require_hard_negative_subsets=require_hard_negative_subsets)
        per_split_capacity[split] = payload
        split_target = int(payload["feasible_target_per_class"])
        meets_required[split] = split_target >= required_targets.get(split, default_target_per_class)
        if split_target < recommended:
            recommended = split_target
            limiting_split = split
    return TargetPlan(
        task_name=samples_by_split[next(iter(samples_by_split))][0].task_name if samples_by_split else "",
        eval_axis=eval_axis,
        default_target_per_class=default_target_per_class,
        recommended_target_per_class=recommended,
        limiting_split=limiting_split,
        per_split_capacity=per_split_capacity,
        required_target_per_class_by_split=required_targets,
        meets_required_target_by_split=meets_required,
        all_required_targets_met=all(meets_required.get(split, False) for split in required_targets),
    )


def plan_multiclass_target(
    samples_by_split: dict[str, list[SampleRecord]],
    *,
    eval_axis: str,
    default_target_per_class: int = DEFAULT_MULTICLASS_TARGET_PER_CLASS,
    required_targets_by_split: dict[str, int] | None = None,
) -> TargetPlan:
    required_targets = dict(required_targets_by_split or DEFAULT_MULTICLASS_TARGET_PER_CLASS_BY_SPLIT)
    per_split_capacity: dict[str, dict[str, object]] = {}
    meets_required: dict[str, bool] = {}
    limiting_split = ""
    recommended = default_target_per_class
    for split, samples in sorted(samples_by_split.items()):
        payload = _multiclass_split_capacity(samples)
        per_split_capacity[split] = payload
        split_target = int(payload["feasible_target_per_class"])
        meets_required[split] = split_target >= required_targets.get(split, default_target_per_class)
        if split_target < recommended:
            recommended = split_target
            limiting_split = split
    return TargetPlan(
        task_name=samples_by_split[next(iter(samples_by_split))][0].task_name if samples_by_split else "",
        eval_axis=eval_axis,
        default_target_per_class=default_target_per_class,
        recommended_target_per_class=recommended,
        limiting_split=limiting_split,
        per_split_capacity=per_split_capacity,
        required_target_per_class_by_split=required_targets,
        meets_required_target_by_split=meets_required,
        all_required_targets_met=all(meets_required.get(split, False) for split in required_targets),
    )


def _resolve_targets_by_split(
    samples_by_split: dict[str, list[SampleRecord]],
    *,
    target_per_class: int | None,
    target_per_class_by_split: dict[str, int] | None,
) -> dict[str, int]:
    if target_per_class is not None and target_per_class_by_split is not None:
        raise ValueError("Set either target_per_class or target_per_class_by_split, not both.")
    if target_per_class_by_split is not None:
        targets = dict(target_per_class_by_split)
    elif target_per_class is not None:
        targets = {split: target_per_class for split in samples_by_split}
    else:
        raise ValueError("A per-class target is required.")

    missing = set(samples_by_split) - set(targets)
    unknown = set(targets) - set(samples_by_split)
    if missing:
        raise ValueError(f"Missing per-class targets for splits: {sorted(missing)}")
    if unknown:
        raise ValueError(f"Targets were provided for unknown splits: {sorted(unknown)}")
    invalid = {split: target for split, target in targets.items() if target <= 0}
    if invalid:
        raise ValueError(f"Per-class targets must be positive: {invalid}")
    return targets


def _allocate_evenly(total: int, groups: list[str]) -> dict[str, int]:
    base = total // len(groups)
    remainder = total % len(groups)
    allocation: dict[str, int] = {}
    for index, name in enumerate(groups):
        allocation[name] = base + (1 if index < remainder else 0)
    return allocation


def _allocate_mixed_negatives(
    counts_by_tag: dict[str, int],
    target_total: int,
) -> dict[str, int]:
    available_tags = [tag for tag, count in counts_by_tag.items() if count > 0]
    if target_total <= 0 or not available_tags:
        return {tag: 0 for tag in counts_by_tag}

    allocation = {tag: 0 for tag in counts_by_tag}
    seed_take = min(target_total, len(available_tags))
    for tag in available_tags[:seed_take]:
        allocation[tag] += 1

    remaining_target = target_total - seed_take
    if remaining_target <= 0:
        return allocation

    remaining_capacity = {
        tag: counts_by_tag[tag] - allocation[tag]
        for tag in available_tags
    }
    remaining_total_capacity = sum(max(value, 0) for value in remaining_capacity.values())
    if remaining_total_capacity <= 0:
        return allocation

    raw_extra: dict[str, float] = {}
    floor_extra: dict[str, int] = {}
    for tag in available_tags:
        share = remaining_target * (remaining_capacity[tag] / remaining_total_capacity)
        raw_extra[tag] = share
        floor_extra[tag] = min(remaining_capacity[tag], int(share))
        allocation[tag] += floor_extra[tag]

    assigned = sum(floor_extra.values())
    leftover = remaining_target - assigned
    if leftover <= 0:
        return allocation

    ranked = sorted(
        available_tags,
        key=lambda tag: (
            raw_extra[tag] - floor_extra[tag],
            remaining_capacity[tag],
            tag,
        ),
        reverse=True,
    )
    for tag in ranked:
        if leftover <= 0:
            break
        extra_room = counts_by_tag[tag] - allocation[tag]
        if extra_room <= 0:
            continue
        take = min(extra_room, leftover)
        allocation[tag] += take
        leftover -= take

    return allocation


def sample_binary_splits_to_target(
    samples_by_split: dict[str, list[SampleRecord]],
    *,
    target_per_class: int | None = None,
    target_per_class_by_split: dict[str, int] | None = None,
    require_hard_negative_subsets: bool,
    seed: int,
) -> tuple[dict[str, list[SampleRecord]], dict[str, dict[str, object]]]:
    targets_by_split = _resolve_targets_by_split(
        samples_by_split,
        target_per_class=target_per_class,
        target_per_class_by_split=target_per_class_by_split,
    )

    sampled: dict[str, list[SampleRecord]] = {}
    stats: dict[str, dict[str, object]] = {}
    for index, (split, samples) in enumerate(sorted(samples_by_split.items())):
        split_target = targets_by_split[split]
        rng = random.Random(seed + index * 997)
        positives = [sample for sample in samples if sample.label == POSITIVE_LABEL]
        negatives_by_tag: dict[str, list[SampleRecord]] = defaultdict(list)
        for sample in samples:
            if sample.label == NEGATIVE_LABEL:
                negatives_by_tag[sample.subset_tag].append(sample)

        selected_positives = _sample_without_replacement(positives, split_target, rng=rng)
        selected_negatives: list[SampleRecord] = []
        if require_hard_negative_subsets:
            available_by_tag = {tag: len(negatives_by_tag.get(tag, [])) for tag in BINARY_HARD_NEGATIVE_TAGS}
            target_by_tag = _allocate_mixed_negatives(available_by_tag, split_target)
            for tag in BINARY_HARD_NEGATIVE_TAGS:
                if target_by_tag[tag] <= 0:
                    continue
                selected_negatives.extend(
                    _sample_without_replacement(negatives_by_tag.get(tag, []), target_by_tag[tag], rng=rng)
                )
        else:
            target_by_tag = {NEGATIVE_STANDARD: split_target}
            selected_negatives = _sample_without_replacement(
                negatives_by_tag.get(NEGATIVE_STANDARD, []),
                split_target,
                rng=rng,
            )
        selected = selected_positives + selected_negatives
        rng.shuffle(selected)
        sampled[split] = selected
        stats[split] = {
            "before": _summarize_records(samples),
            "after": _summarize_records(selected),
            "dropped": len(samples) - len(selected),
            "requested_target_per_class": split_target,
            "negative_target_by_subset": target_by_tag,
            "negative_sampling_mode": "mixed_pool" if require_hard_negative_subsets else "standard_only",
        }
    return sampled, stats


def sample_multiclass_splits_to_target(
    samples_by_split: dict[str, list[SampleRecord]],
    *,
    target_per_class: int | None = None,
    target_per_class_by_split: dict[str, int] | None = None,
    seed: int,
) -> tuple[dict[str, list[SampleRecord]], dict[str, dict[str, object]]]:
    targets_by_split = _resolve_targets_by_split(
        samples_by_split,
        target_per_class=target_per_class,
        target_per_class_by_split=target_per_class_by_split,
    )

    sampled: dict[str, list[SampleRecord]] = {}
    stats: dict[str, dict[str, object]] = {}
    for index, (split, samples) in enumerate(sorted(samples_by_split.items())):
        split_target = targets_by_split[split]
        rng = random.Random(seed + index * 997)
        groups: dict[str, list[SampleRecord]] = defaultdict(list)
        for sample in samples:
            groups[sample.label].append(sample)
        selected: list[SampleRecord] = []
        for label in MULTICLASS_LABELS:
            selected.extend(_sample_without_replacement(groups.get(label, []), split_target, rng=rng))
        rng.shuffle(selected)
        sampled[split] = selected
        stats[split] = {
            "before": _summarize_records(samples),
            "after": _summarize_records(selected),
            "dropped": len(samples) - len(selected),
            "requested_target_per_class": split_target,
        }
    return sampled, stats


def _maximal_nonoverlap_candidates(
    records: list[SampleRecord],
    *,
    blocked: _CoordinateRegistry,
) -> list[SampleRecord]:
    accepted: list[SampleRecord] = []
    temporary = _CoordinateRegistry()
    ordered = sorted(
        records,
        key=lambda sample: (
            sample.cultivar,
            sample.chrom,
            sample.end,
            sample.start,
            sample.sample_id,
        ),
    )
    for sample in ordered:
        if blocked.overlaps(sample) or temporary.overlaps(sample):
            continue
        temporary.add(sample)
        accepted.append(sample)
    return accepted


def _choose_nonoverlap_samples(
    records: list[SampleRecord],
    limit: int,
    *,
    blocked: _CoordinateRegistry,
    rng: random.Random,
) -> list[SampleRecord]:
    available = _maximal_nonoverlap_candidates(records, blocked=blocked)
    if len(available) < limit:
        raise ValueError(
            f"Requested {limit} coordinate-non-overlapping samples, but only {len(available)} are available."
        )
    rng.shuffle(available)
    selected = available[:limit]
    for sample in selected:
        blocked.add(sample)
    return selected


def sample_hard_negative_binary_splits_to_target(
    samples_by_split: dict[str, list[SampleRecord]],
    *,
    target_per_class_by_split: dict[str, int],
    seed: int,
) -> tuple[dict[str, list[SampleRecord]], dict[str, dict[str, object]]]:
    targets = _resolve_targets_by_split(
        samples_by_split,
        target_per_class=None,
        target_per_class_by_split=target_per_class_by_split,
    )
    sampled: dict[str, list[SampleRecord]] = {}
    stats: dict[str, dict[str, object]] = {}
    global_registry = _CoordinateRegistry()
    for index, (split, samples) in enumerate(sorted(samples_by_split.items())):
        target = targets[split]
        rng = random.Random(seed + index * 997)
        positives = [sample for sample in samples if sample.label == POSITIVE_LABEL]
        selected_positives = _choose_nonoverlap_samples(
            positives,
            target,
            blocked=global_registry,
            rng=rng,
        )

        negatives_by_tag: dict[str, list[SampleRecord]] = defaultdict(list)
        for sample in samples:
            if sample.label == NEGATIVE_LABEL and sample.subset_tag in BINARY_HARD_NEGATIVE_TAGS:
                negatives_by_tag[sample.subset_tag].append(sample)
        nonoverlap_capacity_by_tag = {
            tag: len(
                _maximal_nonoverlap_candidates(
                    negatives_by_tag.get(tag, []),
                    blocked=global_registry,
                )
            )
            for tag in BINARY_HARD_NEGATIVE_TAGS
        }
        target_by_tag = _allocate_mixed_negatives(nonoverlap_capacity_by_tag, target)
        if sum(target_by_tag.values()) != target:
            raise ValueError(
                f"Split {split!r} has only {sum(nonoverlap_capacity_by_tag.values())} "
                f"coordinate-non-overlapping hard-negative candidates for target {target}."
            )

        tag_order = sorted(
            BINARY_HARD_NEGATIVE_TAGS,
            key=lambda tag: (
                nonoverlap_capacity_by_tag[tag] - target_by_tag[tag],
                nonoverlap_capacity_by_tag[tag],
                tag,
            ),
        )
        selected_negatives: list[SampleRecord] = []
        for tag in tag_order:
            if target_by_tag[tag] <= 0:
                continue
            selected_negatives.extend(
                _choose_nonoverlap_samples(
                    negatives_by_tag.get(tag, []),
                    target_by_tag[tag],
                    blocked=global_registry,
                    rng=rng,
                )
            )

        selected = selected_positives + selected_negatives
        rng.shuffle(selected)
        sampled[split] = selected
        stats[split] = {
            "before": _summarize_records(samples),
            "after": _summarize_records(selected),
            "dropped": len(samples) - len(selected),
            "requested_target_per_class": target,
            "negative_target_by_subset": target_by_tag,
            "negative_nonoverlap_capacity_by_subset": nonoverlap_capacity_by_tag,
            "negative_sampling_mode": "mixed_pool_coordinate_nonoverlap",
            "coordinate_non_overlap": True,
        }
    return sampled, stats


def sample_cultivar_binary_splits_to_target(
    samples_by_split: dict[str, list[SampleRecord]],
    *,
    target_per_class_by_split: dict[str, int],
    seed: int,
) -> tuple[dict[str, list[SampleRecord]], dict[str, dict[str, object]]]:
    targets = _resolve_targets_by_split(
        samples_by_split,
        target_per_class=None,
        target_per_class_by_split=target_per_class_by_split,
    )
    sampled: dict[str, list[SampleRecord]] = {}
    stats: dict[str, dict[str, object]] = {}
    global_registry = _CoordinateRegistry()
    for index, (split, samples) in enumerate(sorted(samples_by_split.items())):
        target = targets[split]
        rng = random.Random(seed + index * 997)
        registry = global_registry
        positives = [sample for sample in samples if sample.label == POSITIVE_LABEL]
        negatives = [
            sample
            for sample in samples
            if sample.label == NEGATIVE_LABEL and sample.subset_tag == NEGATIVE_STANDARD
        ]
        selected_positives = _choose_nonoverlap_samples(
            positives,
            target,
            blocked=registry,
            rng=rng,
        )
        selected_negatives = _choose_nonoverlap_samples(
            negatives,
            target,
            blocked=registry,
            rng=rng,
        )
        selected = selected_positives + selected_negatives
        rng.shuffle(selected)
        sampled[split] = selected
        stats[split] = {
            "before": _summarize_records(samples),
            "after": _summarize_records(selected),
            "dropped": len(samples) - len(selected),
            "requested_target_per_class": target,
            "negative_target_by_subset": {NEGATIVE_STANDARD: target},
            "negative_sampling_mode": "cultivar_standard_only",
            "coordinate_non_overlap": True,
        }
    return sampled, stats


def sample_multiclass_splits_to_target_nonoverlap(
    samples_by_split: dict[str, list[SampleRecord]],
    *,
    target_per_class_by_split: dict[str, int],
    seed: int,
) -> tuple[dict[str, list[SampleRecord]], dict[str, dict[str, object]]]:
    targets = _resolve_targets_by_split(
        samples_by_split,
        target_per_class=None,
        target_per_class_by_split=target_per_class_by_split,
    )
    sampled: dict[str, list[SampleRecord]] = {}
    stats: dict[str, dict[str, object]] = {}
    global_registry = _CoordinateRegistry()
    for index, (split, samples) in enumerate(sorted(samples_by_split.items())):
        target = targets[split]
        rng = random.Random(seed + index * 997)
        groups: dict[str, list[SampleRecord]] = defaultdict(list)
        for sample in samples:
            groups[sample.label].append(sample)

        registry = global_registry
        selected: list[SampleRecord] = []
        label_order = sorted(MULTICLASS_LABELS, key=lambda label: (len(groups.get(label, [])), label))
        for label in label_order:
            selected.extend(
                _choose_nonoverlap_samples(
                    groups.get(label, []),
                    target,
                    blocked=registry,
                    rng=rng,
                )
            )
        rng.shuffle(selected)
        sampled[split] = selected
        stats[split] = {
            "before": _summarize_records(samples),
            "after": _summarize_records(selected),
            "dropped": len(samples) - len(selected),
            "requested_target_per_class": target,
            "coordinate_non_overlap": True,
        }
    return sampled, stats


def sample_cultivar_multiclass_splits_to_target(
    samples_by_split: dict[str, list[SampleRecord]],
    *,
    target_per_class_by_split: dict[str, int],
    seed: int,
) -> tuple[dict[str, list[SampleRecord]], dict[str, dict[str, object]]]:
    return sample_multiclass_splits_to_target_nonoverlap(
        samples_by_split,
        target_per_class_by_split=target_per_class_by_split,
        seed=seed,
    )


def write_jsonl(path: str | Path, samples: list[SampleRecord]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(asdict(sample), ensure_ascii=False))
            handle.write("\n")


def write_split_outputs(
    output_dir: str | Path,
    split_samples: dict[str, list[SampleRecord]],
    split_stats: dict[str, dict[str, object]],
) -> None:
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    for split, samples in sorted(split_samples.items()):
        write_jsonl(target_dir / f"{split}.jsonl", samples)
        (target_dir / f"stats_{split}.json").write_text(
            json.dumps(split_stats.get(split, {}), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

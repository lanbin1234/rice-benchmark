from __future__ import annotations

from collections import Counter, defaultdict

from .schemas import Interval, SiteRecord, TranscriptModel

TASK_DONOR = "splice_donor"
TASK_ACCEPTOR = "splice_acceptor"
TASK_TIS = "translation_start"
TASK_TTS = "translation_stop"
TASK_UTR3WAY = "utr_cds_3class"


def _merge_intervals(intervals: list[Interval]) -> list[Interval]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda item: (item.start, item.end))
    merged: list[Interval] = [ordered[0]]
    for current in ordered[1:]:
        last = merged[-1]
        if current.start <= last.end:
            merged[-1] = Interval(
                seqid=last.seqid,
                start=last.start,
                end=max(last.end, current.end),
                strand=last.strand,
                feature_type=last.feature_type,
                source_id=last.source_id,
                parent_id=last.parent_id,
            )
            continue
        merged.append(current)
    return merged


def derive_introns(transcript: TranscriptModel) -> list[Interval]:
    if len(transcript.exons) < 2:
        return []
    introns: list[Interval] = []
    for left, right in zip(transcript.exons, transcript.exons[1:]):
        if left.end >= right.start:
            continue
        introns.append(
            Interval(
                seqid=transcript.seqid,
                start=left.end,
                end=right.start,
                strand=transcript.strand,
                feature_type="intron",
                parent_id=transcript.transcript_id,
            )
        )
    return introns


def derive_splice_sites(transcript: TranscriptModel) -> tuple[list[SiteRecord], list[SiteRecord]]:
    donors: list[SiteRecord] = []
    acceptors: list[SiteRecord] = []
    for intron in derive_introns(transcript):
        if intron.length < 2:
            continue
        if transcript.strand == "+":
            donor_start, donor_end = intron.start, intron.start + 2
            acceptor_start, acceptor_end = intron.end - 2, intron.end
        else:
            donor_start, donor_end = intron.end - 2, intron.end
            acceptor_start, acceptor_end = intron.start, intron.start + 2
        donors.append(
            SiteRecord(
                task_name=TASK_DONOR,
                seqid=transcript.seqid,
                anchor_start=donor_start,
                anchor_end=donor_end,
                strand=transcript.strand,
                transcript_id=transcript.transcript_id,
                gene_id=transcript.gene_id,
            )
        )
        acceptors.append(
            SiteRecord(
                task_name=TASK_ACCEPTOR,
                seqid=transcript.seqid,
                anchor_start=acceptor_start,
                anchor_end=acceptor_end,
                strand=transcript.strand,
                transcript_id=transcript.transcript_id,
                gene_id=transcript.gene_id,
            )
        )
    return donors, acceptors


def _codon_interval(transcript: TranscriptModel, kind: str) -> Interval | None:
    if not transcript.cds_parts:
        return None
    cds_start = min(item.start for item in transcript.cds_parts)
    cds_end = max(item.end for item in transcript.cds_parts)
    if cds_end - cds_start < 3:
        return None
    if transcript.strand == "+":
        start = cds_start if kind == "start" else cds_end - 3
    else:
        start = cds_end - 3 if kind == "start" else cds_start
    return Interval(
        seqid=transcript.seqid,
        start=start,
        end=start + 3,
        strand=transcript.strand,
        feature_type=f"{kind}_codon",
        parent_id=transcript.transcript_id,
    )


def derive_translation_sites(transcript: TranscriptModel) -> tuple[SiteRecord | None, SiteRecord | None]:
    start_codon = _codon_interval(transcript, "start")
    stop_codon = _codon_interval(transcript, "stop")
    start_record = None
    stop_record = None
    if start_codon is not None:
        start_record = SiteRecord(
            task_name=TASK_TIS,
            seqid=transcript.seqid,
            anchor_start=start_codon.start,
            anchor_end=start_codon.end,
            strand=transcript.strand,
            transcript_id=transcript.transcript_id,
            gene_id=transcript.gene_id,
        )
    if stop_codon is not None:
        stop_record = SiteRecord(
            task_name=TASK_TTS,
            seqid=transcript.seqid,
            anchor_start=stop_codon.start,
            anchor_end=stop_codon.end,
            strand=transcript.strand,
            transcript_id=transcript.transcript_id,
            gene_id=transcript.gene_id,
        )
    return start_record, stop_record


def count_internal_windows(
    intervals: list[Interval],
    *,
    window_size: int,
    boundary_slack: int = 0,
    step_size: int = 1,
) -> int:
    if step_size < 1:
        raise ValueError("step_size must be at least 1.")
    total = 0
    for interval in _merge_intervals(intervals):
        usable_start = interval.start + boundary_slack
        usable_end = interval.end - boundary_slack
        usable_length = usable_end - usable_start
        if usable_length < window_size:
            continue
        max_start = usable_end - window_size
        count = ((max_start - usable_start) // step_size) + 1
        total += count
        if usable_start + (count - 1) * step_size != max_start:
            total += 1
    return total


def summarize_candidate_capacity(
    transcripts: dict[str, TranscriptModel],
    *,
    window_size: int,
    boundary_slack: int = 16,
    step_size: int = 32,
) -> dict[str, object]:
    by_seqid: dict[str, Counter[str]] = defaultdict(Counter)
    totals: Counter[str] = Counter()
    transcripts_with_complete_utr = 0

    for transcript in transcripts.values():
        donors, acceptors = derive_splice_sites(transcript)
        start_site, stop_site = derive_translation_sites(transcript)

        by_seqid[transcript.seqid][TASK_DONOR] += len(donors)
        by_seqid[transcript.seqid][TASK_ACCEPTOR] += len(acceptors)
        totals[TASK_DONOR] += len(donors)
        totals[TASK_ACCEPTOR] += len(acceptors)

        if start_site is not None:
            by_seqid[transcript.seqid][TASK_TIS] += 1
            totals[TASK_TIS] += 1
        if stop_site is not None:
            by_seqid[transcript.seqid][TASK_TTS] += 1
            totals[TASK_TTS] += 1

        has_complete_utr = bool(transcript.utr5_parts and transcript.utr3_parts and transcript.cds_parts)
        if has_complete_utr:
            transcripts_with_complete_utr += 1
        utr5_capacity = count_internal_windows(
            transcript.utr5_parts,
            window_size=window_size,
            boundary_slack=boundary_slack,
            step_size=step_size,
        )
        cds_capacity = count_internal_windows(
            transcript.cds_parts,
            window_size=window_size,
            boundary_slack=boundary_slack,
            step_size=step_size,
        )
        utr3_capacity = count_internal_windows(
            transcript.utr3_parts,
            window_size=window_size,
            boundary_slack=boundary_slack,
            step_size=step_size,
        )
        by_seqid[transcript.seqid]["utr5_windows"] += utr5_capacity
        by_seqid[transcript.seqid]["cds_windows"] += cds_capacity
        by_seqid[transcript.seqid]["utr3_windows"] += utr3_capacity
        totals["utr5_windows"] += utr5_capacity
        totals["cds_windows"] += cds_capacity
        totals["utr3_windows"] += utr3_capacity

    return {
        "window_size": window_size,
        "boundary_slack": boundary_slack,
        "step_size": step_size,
        "transcript_count": len(transcripts),
        "transcripts_with_complete_utr": transcripts_with_complete_utr,
        "totals": dict(totals),
        "by_seqid": {seqid: dict(counter) for seqid, counter in sorted(by_seqid.items())},
    }

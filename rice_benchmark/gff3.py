from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from .schemas import Interval, TranscriptModel

TRANSCRIPT_TYPES = {
    "mrna",
    "transcript",
    "rna",
    "ncrna",
    "trna",
    "rrna",
    "scrna",
    "snrna",
    "snorna",
    "lncrna",
    "primary_transcript",
}
FIVE_PRIME_UTR_TYPES = {"five_prime_utr", "5utr", "five_prime_utr_region"}
THREE_PRIME_UTR_TYPES = {"three_prime_utr", "3utr", "three_prime_utr_region"}


def parse_attributes(payload: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in payload.strip().split(";"):
        if not item:
            continue
        if "=" in item:
            key, value = item.split("=", 1)
        elif " " in item:
            key, value = item.split(" ", 1)
        else:
            key, value = item, ""
        result[key.strip()] = value.strip()
    return result


def parse_gff3(path: str | Path) -> list[Interval]:
    intervals: list[Interval] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = raw_line.rstrip("\n").split("\t")
            if len(parts) != 9:
                raise ValueError(f"Malformed GFF3 line {line_number} in {path}.")
            seqid, _, feature_type, start, end, _, strand, _, attributes = parts
            attr_map = parse_attributes(attributes)
            interval = Interval(
                seqid=seqid,
                start=int(start) - 1,
                end=int(end),
                strand=strand,
                feature_type=feature_type,
                source_id=attr_map.get("ID"),
                parent_id=attr_map.get("Parent"),
            )
            intervals.append(interval)
    if not intervals:
        raise ValueError(f"No GFF3 features found in {path}.")
    return intervals


def build_transcript_models(features: list[Interval]) -> dict[str, TranscriptModel]:
    transcripts: dict[str, TranscriptModel] = {}
    transcript_to_gene: dict[str, str | None] = {}

    for feature in features:
        feature_name = feature.feature_type.lower()
        if feature_name in TRANSCRIPT_TYPES and feature.source_id:
            gene_id = None
            if feature.parent_id:
                gene_id = feature.parent_id.split(",")[0]
            transcripts[feature.source_id] = TranscriptModel(
                transcript_id=feature.source_id,
                gene_id=gene_id,
                seqid=feature.seqid,
                strand=feature.strand,
            )
            transcript_to_gene[feature.source_id] = gene_id

    pending_children: dict[str, list[Interval]] = defaultdict(list)
    for feature in features:
        feature_name = feature.feature_type.lower()
        if feature_name in TRANSCRIPT_TYPES:
            continue
        if not feature.parent_id:
            continue
        for parent_id in feature.parent_id.split(","):
            pending_children[parent_id].append(feature)

    for transcript_id, children in pending_children.items():
        if transcript_id not in transcripts:
            exemplar = children[0]
            transcripts[transcript_id] = TranscriptModel(
                transcript_id=transcript_id,
                gene_id=None,
                seqid=exemplar.seqid,
                strand=exemplar.strand,
            )
        transcript = transcripts[transcript_id]
        for child in children:
            feature_name = child.feature_type.lower()
            interval = Interval(
                seqid=child.seqid,
                start=child.start,
                end=child.end,
                strand=child.strand,
                feature_type=child.feature_type,
                source_id=child.source_id,
                parent_id=transcript_id,
            )
            if feature_name == "exon":
                transcript.exons.append(interval)
            elif feature_name == "cds":
                transcript.cds_parts.append(interval)
            elif feature_name in FIVE_PRIME_UTR_TYPES:
                transcript.utr5_parts.append(interval)
            elif feature_name in THREE_PRIME_UTR_TYPES:
                transcript.utr3_parts.append(interval)

    for transcript in transcripts.values():
        transcript.exons.sort(key=lambda item: (item.start, item.end))
        transcript.cds_parts.sort(key=lambda item: (item.start, item.end))
        transcript.utr5_parts.sort(key=lambda item: (item.start, item.end))
        transcript.utr3_parts.sort(key=lambda item: (item.start, item.end))
        if transcript.gene_id is None:
            transcript.gene_id = transcript_to_gene.get(transcript.transcript_id)

    return transcripts

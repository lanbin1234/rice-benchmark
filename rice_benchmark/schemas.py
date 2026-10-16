from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, order=True)
class Interval:
    seqid: str
    start: int
    end: int
    strand: str
    feature_type: str
    source_id: str | None = None
    parent_id: str | None = None

    @property
    def length(self) -> int:
        return self.end - self.start

    def midpoint(self) -> int:
        if self.end <= self.start:
            raise ValueError("Interval end must be greater than start.")
        return self.start + (self.length - 1) // 2


@dataclass(frozen=True)
class SiteRecord:
    task_name: str
    seqid: str
    anchor_start: int
    anchor_end: int
    strand: str
    transcript_id: str | None = None
    gene_id: str | None = None
    source_id: str | None = None

    def midpoint(self) -> int:
        return self.anchor_start + (self.anchor_end - self.anchor_start - 1) // 2


@dataclass(frozen=True)
class SequenceRecord:
    name: str
    sequence: str

    @property
    def length(self) -> int:
        return len(self.sequence)


@dataclass
class TranscriptModel:
    transcript_id: str
    gene_id: str | None
    seqid: str
    strand: str
    exons: list[Interval] = field(default_factory=list)
    cds_parts: list[Interval] = field(default_factory=list)
    utr5_parts: list[Interval] = field(default_factory=list)
    utr3_parts: list[Interval] = field(default_factory=list)


@dataclass(frozen=True)
class SplitUnit:
    block_id: str
    seqid: str
    start: int
    end: int
    weight: float

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class SplitManifestEntry:
    split: str
    block_id: str
    seqid: str
    start: int
    end: int
    weight: float


@dataclass(frozen=True)
class GenomeSplitUnit:
    cultivar: str
    fasta: str
    gff3: str
    weight: float
    stats_json: str | None = None


@dataclass(frozen=True)
class GenomeSplitEntry:
    split: str
    cultivar: str
    fasta: str
    gff3: str
    weight: float
    stats_json: str | None = None

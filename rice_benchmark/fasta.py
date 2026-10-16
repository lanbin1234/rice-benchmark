from __future__ import annotations

from pathlib import Path

from .schemas import SequenceRecord

_RC_TABLE = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def load_fasta(path: str | Path) -> dict[str, SequenceRecord]:
    records: dict[str, SequenceRecord] = {}
    current_name: str | None = None
    chunks: list[str] = []

    with Path(path).open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_name is not None:
                    sequence = "".join(chunks).upper()
                    records[current_name] = SequenceRecord(current_name, sequence)
                current_name = line[1:].split()[0]
                chunks = []
                continue
            if current_name is None:
                raise ValueError(f"FASTA payload found before header in {path}.")
            chunks.append(line)

    if current_name is not None:
        records[current_name] = SequenceRecord(current_name, "".join(chunks).upper())

    if not records:
        raise ValueError(f"No FASTA records found in {path}.")
    return records


def reverse_complement(sequence: str) -> str:
    return sequence.translate(_RC_TABLE)[::-1]


def extract_window(
    sequences: dict[str, SequenceRecord],
    seqid: str,
    start: int,
    end: int,
    strand: str = "+",
) -> str:
    if seqid not in sequences:
        raise KeyError(f"Sequence {seqid!r} not found in FASTA.")
    if start < 0 or end > sequences[seqid].length or start >= end:
        raise ValueError(f"Invalid window [{start}, {end}) on {seqid}.")
    sequence = sequences[seqid].sequence[start:end]
    return reverse_complement(sequence) if strand == "-" else sequence

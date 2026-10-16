from __future__ import annotations

import argparse
from pathlib import Path


def build_keep_seqids(prefix: str, count: int) -> set[str]:
    return {f"{prefix}{idx}" for idx in range(1, count + 1)}


def filter_fasta(input_path: Path, output_path: Path, keep_seqids: set[str]) -> tuple[int, int]:
    kept = 0
    skipped = 0
    write_record = False

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with input_path.open("r", encoding="utf-8") as src, output_path.open("w", encoding="utf-8", newline="\n") as dst:
        for raw_line in src:
            if raw_line.startswith(">"):
                seqid = raw_line[1:].strip().split()[0]
                write_record = seqid in keep_seqids
                if write_record:
                    kept += 1
                    dst.write(raw_line)
                else:
                    skipped += 1
                continue
            if write_record:
                dst.write(raw_line)
    return kept, skipped


def filter_gff(input_path: Path, output_path: Path, keep_seqids: set[str]) -> tuple[int, int]:
    kept = 0
    skipped = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with input_path.open("r", encoding="utf-8") as src, output_path.open("w", encoding="utf-8", newline="\n") as dst:
        for raw_line in src:
            if raw_line.startswith("##sequence-region"):
                parts = raw_line.strip().split()
                if len(parts) >= 2 and parts[1] in keep_seqids:
                    dst.write(raw_line)
                continue
            if raw_line.startswith("#"):
                dst.write(raw_line)
                continue

            fields = raw_line.rstrip("\n").split("\t")
            if len(fields) < 9:
                continue

            if fields[0] in keep_seqids:
                kept += 1
                dst.write(raw_line)
            else:
                skipped += 1
    return kept, skipped


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter a genome FASTA and GFF to keep only canonical chromosomes such as Chr1..Chr12.",
    )
    parser.add_argument("--fasta-in", required=True, help="Input FASTA path.")
    parser.add_argument("--gff-in", required=True, help="Input GFF3/GFF path.")
    parser.add_argument("--fasta-out", required=True, help="Filtered FASTA output path.")
    parser.add_argument("--gff-out", required=True, help="Filtered GFF output path.")
    parser.add_argument(
        "--chrom-prefix",
        default="Chr",
        help="Chromosome prefix. Default keeps Chr1..Chr12.",
    )
    parser.add_argument(
        "--chrom-count",
        type=int,
        default=12,
        help="Number of canonical chromosomes to keep.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    keep_seqids = build_keep_seqids(args.chrom_prefix, args.chrom_count)

    fasta_in = Path(args.fasta_in)
    gff_in = Path(args.gff_in)
    fasta_out = Path(args.fasta_out)
    gff_out = Path(args.gff_out)

    fasta_kept, fasta_skipped = filter_fasta(fasta_in, fasta_out, keep_seqids)
    gff_kept, gff_skipped = filter_gff(gff_in, gff_out, keep_seqids)

    print(f"Kept FASTA records: {fasta_kept}")
    print(f"Skipped FASTA records: {fasta_skipped}")
    print(f"Kept GFF features: {gff_kept}")
    print(f"Skipped GFF features: {gff_skipped}")
    print(f"FASTA output: {fasta_out}")
    print(f"GFF output: {gff_out}")


if __name__ == "__main__":
    main()

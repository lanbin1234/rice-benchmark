# Rice Genome Foundation Model Benchmark


The benchmark uses 512-bp sequence windows and five tasks:

- splice_donor: binary splice-donor-site recognition
- splice_acceptor: binary splice-acceptor-site recognition
- translation_start: binary translation-start-site recognition
- translation_stop: binary translation-stop-site recognition
- utr_cds_3class: three-class classification of 5'UTR, CDS, and 3'UTR windows

The two evaluation axes are hard_negative and cultivar_held_out. The supported models are DNABERT-2, PlantCAD2, NT-v2, AgroNT, and OneGenomeRice. Each model can be evaluated with frozen_feature or fine_tuning.


## Input Data

Each genome requires a nucleotide FASTA file and a GFF3 annotation file. FASTA sequence identifiers must match the identifiers in the GFF3 file. Transcript, exon, CDS, and UTR annotations should be available where required by the task.

Optional canonical-chromosome filtering:

~~~bash
python scripts/filter_canonical_chromosomes.py --fasta-in /path/to/genomes/input.fa --gff-in /path/to/genomes/input.gff3 --fasta-out /path/to/genomes/input.canonical.fa --gff-out /path/to/genomes/input.canonical.gff3 --prefix Chr --count 12
~~~

Use the filtered FASTA and GFF3 consistently for capacity reports, manifests, and final datasets.

## Dataset Construction

### 1. Inspect annotation capacity

Before sampling, inspect the available sites and transcript-region windows:

~~~bash
python -m rice_benchmark.cli capacity-stats --gff3 /path/to/genomes/cultivar_A.gff3 --window-size 512 --boundary-slack 16 --step-size 32 --output /path/to/prepared/cultivar_A.capacity.json
~~~

Repeat this for every genome that contributes samples.

### 2. Build a split manifest

The manifest assigns chromosome, contig, or block units to train, validation, and test before sequence windows are extracted. This limits leakage from nearby or overlapping windows:

~~~bash
python -m rice_benchmark.cli make-manifest --fasta /path/to/genomes/cultivar_A.fa --ratio train=0.70 val=0.15 test=0.15 --stats-json /path/to/prepared/cultivar_A.capacity.json --weight-key total_events --min-block-size 1000000 --seed 13 --output /path/to/prepared/cultivar_A.manifest.json
~~~

Apply the same split policy and seed to every genome used for train or validation.

### 3. Inspect task capacity

For example:

~~~bash
python -m rice_benchmark.cli inspect-hard-negative-capacity --fasta /path/to/genomes/cultivar_A.fa --gff3 /path/to/genomes/cultivar_A.gff3 --cultivar cultivar_A --manifest /path/to/prepared/cultivar_A.manifest.json --task splice_donor --window-size 512 --seed 13 --output /path/to/prepared/splice_donor.capacity.json
~~~

Valid task names are splice_donor, splice_acceptor, translation_start, translation_stop, and utr_cds_3class.

### 4. Build hard-negative datasets

For the formal multi-genome design, create a JSON list with one entry per contributing genome. Each entry must contain cultivar, fasta, gff3, and manifest fields. Save it as /path/to/prepared/hard_negative_genomes.json.

~~~json
[{"cultivar": "cultivar_A", "fasta": "/path/to/genomes/cultivar_A.fa", "gff3": "/path/to/genomes/cultivar_A.gff3", "manifest": "/path/to/prepared/cultivar_A.manifest.json"}]
~~~

The following loop builds all four binary tasks. The target numbers are per class:

~~~bash
DATA_ROOT=/path/to/prepared
GENOME_SPECS=$DATA_ROOT/hard_negative_genomes.json
for TASK in splice_donor splice_acceptor translation_start translation_stop; do
  python -m rice_benchmark.cli inspect-multi-genome-hard-negative-capacity --genome-specs-json $GENOME_SPECS --task $TASK --window-size 512 --seed 13 --output $DATA_ROOT/hard_negative/$TASK.capacity.json
  python -m rice_benchmark.cli build-multi-genome-hard-negative-dataset --genome-specs-json $GENOME_SPECS --task $TASK --window-size 512 --target-per-class-by-split train=16000 val=2000 test=2000 --seed 13 --output-dir $DATA_ROOT/hard_negative/$TASK
done
~~~

Build utr_cds_3class separately with per-class targets such as train=8000, val=1000, and test=1000:

~~~bash
python -m rice_benchmark.cli build-multi-genome-hard-negative-dataset --genome-specs-json /path/to/prepared/hard_negative_genomes.json --task utr_cds_3class --window-size 512 --boundary-slack 16 --step-size 32 --target-per-class-by-split train=8000 val=1000 test=1000 --seed 13 --output-dir /path/to/prepared/hard_negative/utr_cds_3class
~~~

### 5. Build cross-cultivar datasets

Create a JSON list for the cultivars used for train and validation. Each entry uses the same cultivar, fasta, gff3, and manifest fields. Pass the held-out genome separately:

~~~bash
TRAIN_SPECS=/path/to/prepared/cross_cultivar_train_genomes.json
TEST_FASTA=/path/to/genomes/held_out_cultivar.fa
TEST_GFF3=/path/to/genomes/held_out_cultivar.gff3
for TASK in splice_donor splice_acceptor translation_start translation_stop; do
  python -m rice_benchmark.cli inspect-multi-genome-cultivar-held-out-capacity --train-genome-specs-json $TRAIN_SPECS --test-fasta $TEST_FASTA --test-gff3 $TEST_GFF3 --test-cultivar held_out_cultivar --task $TASK --window-size 512 --seed 13 --output /path/to/prepared/cultivar_held_out/$TASK.capacity.json
  python -m rice_benchmark.cli build-multi-genome-cultivar-held-out-dataset --train-genome-specs-json $TRAIN_SPECS --test-fasta $TEST_FASTA --test-gff3 $TEST_GFF3 --test-cultivar held_out_cultivar --task $TASK --window-size 512 --target-per-class-by-split train=16000 val=2000 test=2000 --seed 13 --output-dir /path/to/prepared/cultivar_held_out/$TASK
done
~~~

Use the same command pair for utr_cds_3class, adding boundary-slack 16 and step-size 32, and changing the targets to train=8000 val=1000 test=1000.

### 6. Validate every dataset

Run validation before training:

~~~bash
python scripts/validate_benchmark_dataset.py --dataset-dir /path/to/prepared/hard_negative/splice_donor --task splice_donor --eval-axis hard_negative --expected-per-class train=16000 val=2000 test=2000 --window-size 512 --require-coordinate-non-overlap
~~~

For the three-class task use train=8000 val=1000 test=1000. For cross-cultivar data use eval-axis cultivar_held_out and add the cultivar restrictions required by the study design.

## Training

### 1. Create a run configuration

Each run represents one model, task, evaluation axis, and training mode:

~~~bash
python -m rice_benchmark.cli write-run-config --model-name DNABERT-2 --model-path /path/to/models/DNABERT-2-117M --tokenizer-path /path/to/models/DNABERT-2-117M --task splice_donor --eval-axis hard_negative --mode frozen_feature --dataset-dir /path/to/prepared/hard_negative/splice_donor --output-dir /path/to/runs/dnabert2_splice_donor_hard_frozen --config-path /path/to/runs/dnabert2_splice_donor_hard_frozen/config.json
~~~

### 2. Run one combination

~~~bash
python -m rice_benchmark.manual_runner --config /path/to/runs/dnabert2_splice_donor_hard_frozen/config.json --per-device-train-batch-size 8 --per-device-eval-batch-size 16 --num-devices 1 --precision fp16
~~~

### 3. Run with FSDP

Setting num-devices alone does not distribute the model. Use torchrun and the fsdp strategy for multi-GPU training:

~~~bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 -m rice_benchmark.manual_runner --config /path/to/runs/ntv2_splice_donor_hard_frozen/config.json --per-device-train-batch-size 16 --per-device-eval-batch-size 32 --num-devices 2 --distributed-strategy fsdp --precision bf16
~~~



## Outputs

Each dataset directory contains train.jsonl, val.jsonl, test.jsonl, and statistics. Each run directory contains config.json, best_checkpoint.pt, train_log.json, and run_summary.json. The summary records the selected epoch, validation metric, test metrics, and stratified test metrics.

## Supplementary Baselines and Analyses

This section explains how to run the two non-foundation-model baselines (a from-scratch CNN and a 4-mer k-mer logistic regression) and the two supplementary analyses (motif-matched negatives and sequence-similarity stratification) reported in the manuscript.

### Dependencies

These scripts require the benchmark environment plus the following packages:

```bash
pip install torch transformers numpy scikit-learn
```

### Setup

All scripts import the `rice_benchmark` package, so add the repository root to `PYTHONPATH` before running:

```bash
export PYTHONPATH=/path/to/rice-benchmark:$PYTHONPATH
```

### Input data

The baselines and analyses read the same `train.jsonl` / `val.jsonl` / `test.jsonl` files produced by the benchmark dataset builder. Each line is a JSON object containing at least the `sequence` (the 512-bp DNA window) and `label` fields. The directory layout follows the two evaluation axes, e.g. `/path/to/dataset/<axis>/<task>/`, where `<axis>` is `hard_negative` or `cultivar_held_out` and `<task>` is one of the five task names.

### 1. Non-foundation-model baselines

#### From-scratch CNN (`cnn_baseline.py`)

Trains a small dilated CNN from scratch on one task directory and reports the same metrics as the main benchmark.

```bash
python cnn_baseline.py \
  --data-dir /path/to/dataset/<axis>/<task> \
  --output /path/to/cnn_metrics.json
```

`--data-dir` must contain `train.jsonl`, `val.jsonl`, and `test.jsonl`. Optional arguments: `--seed`, `--lr`, `--batch-size`, `--max-epochs`, `--patience`, `--cpu`.

#### k-mer logistic regression (`kmer_baseline.py`)

Fits a 4-mer logistic regression on the same task directory.

```bash
python kmer_baseline.py \
  --data-dir /path/to/dataset/<axis>/<task> \
  --output /path/to/kmer_metrics.json
```

Optional arguments: `--C` (regularization strength), `--max-iter`.

### 2. Experiment A: motif-matched negative samples

This analysis builds pseudo-site and GC-matched negative samples for the held-out cultivar and re-evaluates the existing cross-cultivar checkpoints against them.

#### Step 1 — Build the held-out-cultivar hard-negative test set (`build_zh11_hard_negatives.py`)

```bash
python build_zh11_hard_negatives.py \
  --fasta /path/to/held_out_cultivar.fasta \
  --gff3  /path/to/held_out_cultivar.gff \
  --task <task> \
  --output-dir /path/to/exp_a/<task>
```

Run once per binary task (`splice_donor`, `splice_acceptor`, `translation_start`, `translation_stop`). This produces three test subsets (`test_standard.jsonl`, `test_pseudo.jsonl`, `test_gc_matched.jsonl`) and a `build_stats.json`.

#### Step 2 — Evaluate with a cross-cultivar checkpoint (`evaluate_motif_matched.py`)

```bash
python evaluate_motif_matched.py \
  --run-summary /path/to/checkpoints/<task>/<mode>/run_summary.json \
  --checkpoint  /path/to/checkpoints/<task>/<mode>/best_checkpoint.pt \
  --test-dir /path/to/exp_a/<task> \
  --output /path/to/exp_a/<task>/metrics.json
```

Optional arguments: `--batch-size`, `--precision {fp32,fp16,bf16}`, `--cpu`.

### 3. Experiment B: sequence-similarity stratification

This analysis computes, for every held-out test sample, the sequence identity to its nearest training window and summarizes performance per identity bin.

#### Step 1 — Per-sample prediction (`predict_test.py`)

```bash
python predict_test.py \
  --run-summary /path/to/checkpoints/<task>/<mode>/run_summary.json \
  --checkpoint  /path/to/checkpoints/<task>/<mode>/best_checkpoint.pt \
  --test-jsonl /path/to/dataset/cultivar_held_out/<task>/test.jsonl \
  --output /path/to/exp_b/predictions.jsonl
```

#### Step 2 — Identity stratification (`similarity_stratify.py`, CPU-only)

```bash
python similarity_stratify.py \
  --test-jsonl  /path/to/dataset/cultivar_held_out/<task>/test.jsonl \
  --train-jsonl /path/to/dataset/cultivar_held_out/<task>/train.jsonl \
  --predictions /path/to/exp_b/predictions.jsonl \
  --output /path/to/exp_b/similarity_stratified.csv
```


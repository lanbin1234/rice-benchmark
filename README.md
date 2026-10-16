# Rice Genome Foundation Model Benchmark


The benchmark uses 512-bp sequence windows and five tasks:

- splice_donor: binary splice-donor-site recognition
- splice_acceptor: binary splice-acceptor-site recognition
- translation_start: binary translation-start-site recognition
- translation_stop: binary translation-stop-site recognition
- utr_cds_3class: three-class classification of 5'UTR, CDS, and 3'UTR windows

The two evaluation axes are hard_negative and cultivar_held_out. The supported models are DNABERT-2, PlantCAD2, NT-v2, AgroNT, and OneGenomeRice. Each model can be evaluated with frozen_feature or fine_tuning.

All paths in this README are placeholders. Replace /path/to/benchmark, /path/to/genomes, /path/to/models, and /path/to/prepared with paths in your own environment. No command assumes a particular workstation, cluster, username, or drive letter.

## Included Files

The release keeps only the code needed for data construction and downstream training:

~~~text
rice_benchmark_github/
├── rice_benchmark/
│   ├── cli.py                 # dataset and run-configuration CLI
│   ├── dataset.py             # sample generation and balanced sampling
│   ├── fasta.py               # FASTA loading and window extraction
│   ├── gff3.py                # GFF3 parsing and transcript construction
│   ├── manual_runner.py       # unified training and evaluation
│   ├── model_registry.py      # supported models and defaults
│   ├── protocol.py            # common training protocol
│   ├── schemas.py             # typed pipeline records
│   ├── splits.py              # chromosome, contig, and block manifests
│   └── tasks.py               # functional-site and region definitions
├── scripts/
│   ├── filter_canonical_chromosomes.py
│   └── validate_benchmark_dataset.py
└── requirements-data-build.txt
~~~

## Installation

Dataset construction uses Python's standard library only:

~~~bash
cd /path/to/benchmark/rice_benchmark_github
python -m venv .venv-data
source .venv-data/bin/activate
python -m pip install -r requirements-data-build.txt
python -m rice_benchmark.cli --help
~~~

Training requires a compatible PyTorch build and a model-specific environment.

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

Build utr_cds_3class separately with per-class targets train=8000, val=1000, and test=1000:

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

### Common protocol

The unified runner uses a one-hidden-layer MLP classifier and masked mean pooling over backbone hidden states. Early stopping has patience 5. Binary tasks select the best checkpoint by validation MCC; utr_cds_3class selects it by validation Macro-F1. The test set is evaluated with that best checkpoint.

The default effective global batch size is 256 for frozen_feature and 64 for fine_tuning. Gradient accumulation reaches the target global batch size, so per-device batch size controls GPU memory. The default scheduler is cosine decay with a 6% warm-up ratio, and the default seed is 13.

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

### 4. Run every task for one model

The following template runs 20 combinations: five tasks, two evaluation axes, and two training modes. Run it once in the environment compatible with the selected model, then repeat it for each other model with its own path, environment, batch sizes, and precision.

~~~bash
#!/usr/bin/env bash
set -euo pipefail
BENCHMARK_ROOT=/path/to/benchmark/rice_benchmark_github
DATA_ROOT=/path/to/prepared
MODEL_NAME=DNABERT-2
MODEL_PATH=/path/to/models/DNABERT-2-117M
RUN_ROOT=/path/to/runs/$MODEL_NAME
TRAIN_BATCH=8
EVAL_BATCH=16
NUM_DEVICES=1
PRECISION=fp16
cd $BENCHMARK_ROOT
for AXIS in hard_negative cultivar_held_out; do
  for TASK in splice_donor splice_acceptor translation_start translation_stop utr_cds_3class; do
    for MODE in frozen_feature fine_tuning; do
      DATASET_DIR=$DATA_ROOT/$AXIS/$TASK
      RUN_DIR=$RUN_ROOT/$AXIS-$TASK-$MODE
      mkdir -p $RUN_DIR
      python -m rice_benchmark.cli write-run-config --model-name $MODEL_NAME --model-path $MODEL_PATH --tokenizer-path $MODEL_PATH --task $TASK --eval-axis $AXIS --mode $MODE --dataset-dir $DATASET_DIR --output-dir $RUN_DIR --config-path $RUN_DIR/config.json
      python -m rice_benchmark.manual_runner --config $RUN_DIR/config.json --per-device-train-batch-size $TRAIN_BATCH --per-device-eval-batch-size $EVAL_BATCH --num-devices $NUM_DEVICES --precision $PRECISION
    done
  done
done
~~~


## Outputs

Each dataset directory contains train.jsonl, val.jsonl, test.jsonl, and statistics. Each run directory contains config.json, best_checkpoint.pt, train_log.json, and run_summary.json. The summary records the selected epoch, validation metric, test metrics, and stratified test metrics.


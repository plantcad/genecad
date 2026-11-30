# Run-script templates

GeneCAD runs are recorded as bash scripts so that anyone can see exactly what was done and repeat it. Fill in the blanks from the conversation; leave a comment for every non-default option explaining *why* (ideally in the user's own biological terms).

## Conventions

- One script per run; one output directory per script. Name both after the species and purpose, e.g. `run_Zmays_predict.sh` -> `results/Zmays_v1/`.
- Absolute paths, `set -euo pipefail`, and all output tee'd to a log in the output directory.
- Record the GeneCAD version and the full command in the log so the run is self-describing.
- Keep defaults implicit unless the user chose them deliberately; list every non-default flag with a comment.
- Never put tokens or API keys in a script.

## Local / interactive GPU machine

```bash
#!/usr/bin/env bash
# run_<Species>_predict.sh
# Purpose : Annotate <Species> genome (<assembly name/version>) with GeneCAD.
# Author  : <user>      Date: <YYYY-MM-DD>
# Notes   : <why any non-default options were chosen, e.g. "compact genome,
#            introns reported as short -> lowered --min-intron-length">
set -euo pipefail

GENECAD_DIR=/abs/path/to/genecad          # clone with the .venv
FASTA=/abs/path/to/genome.fa
OUT=/abs/path/to/results/<Species>_v1     # one FASTA per output directory
SPECIES=<Species>
MODE=plant                                # plant | animal (experimental)

source "$GENECAD_DIR/.venv/bin/activate"
mkdir -p "$OUT"
LOG="$OUT/run_$(date +%Y%m%d_%H%M%S).log"

{
  echo "Started: $(date)"
  echo "Host   : $(hostname)"
  genecad --version
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  set -x
  genecad predict \
    -i "$FASTA" \
    -o "$OUT" \
    -s "$SPECIES" \
    -m "$MODE" \
    --cpu-workers 8
    # Add deliberate non-default flags here, one per line, each with a comment.
  set +x
  echo "Finished: $(date)"
} 2>&1 | tee "$LOG"

# Re-running this script resumes an interrupted run (finished steps are skipped).
# Final annotation: $OUT/${SPECIES}_GeneCAD_final.gff
```

## SLURM

Use the same body, with a scheduler header. Ask the user for partition, account, time and module names rather than guessing.

```bash
#!/usr/bin/env bash
#SBATCH --job-name=genecad_<Species>
#SBATCH --partition=<gpu partition>
#SBATCH --account=<account>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=<e.g. 64G>          # frame-aware decoding needs ~0.35 GB per Mb of chromosome
#SBATCH --time=<HH:MM:SS>
#SBATCH --output=logs/%x_%j.out
set -euo pipefail

# module load cuda/12.8 ...       # only if the site requires it
# ... same variables and genecad predict block as above ...
```

Create `logs/` before `sbatch`. Multi-GPU on one node: `--gres=gpu:N` and `--gpus all`. Models must already be in the Hugging Face cache if compute nodes have no internet.

## Container

```bash
apptainer exec --nv --bind "$PWD:/workspace" --pwd /workspace genecad.sif \
  /usr/local/bin/genecad bash predict.sh \
  -i /workspace/genome.fa -o /workspace/results/<Species>_v1 -s <Species> -m plant
```

Paths inside the script are container paths under the bound directory.

## Evaluation script

```bash
#!/usr/bin/env bash
# run_<Species>_evaluate.sh : compare GeneCAD output to a reference annotation
set -euo pipefail
source /abs/path/to/genecad/.venv/bin/activate

genecad evaluate \
  --ref   /abs/path/reference_protein_coding.gff3 \
  --pred  /abs/path/results/<Species>_v1/<Species>_GeneCAD_final.gff \
  --fasta /abs/path/genome.fa \
  --lineage embryophyta_odb10 \
  --cpu 16 \
  --output /abs/path/results/<Species>_v1/<Species>_eval_report.txt
# Add --skip-busco if BUSCO is not installed. The reference must be filtered to protein-coding genes first.
```

## Questions to settle before filling in a script

Ask the ones you cannot answer from the files and environment, grouped in one message:

- Species/clade and assembly; whether it is soft-masked or has many small scaffolds (all sequences, or `--top-n-contigs`?).
- Anything they know about the genome that affects decoding, such as very short introns, unusual gene density, or non-canonical splice sites (relevant to `--min-intron-length` and `--allow-u12-introns`).
- Whether partial gene models should be kept (`--keep-partial`) or only complete ORFs reported.
- Where it will run (workstation, SLURM, container, cloud), GPU type, and available disk and RAM.
- Whether a reference annotation exists for evaluation, and what it contains.

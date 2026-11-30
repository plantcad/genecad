# Run-script templates

GeneCAD runs are recorded as bash scripts so that anyone can see exactly what was done and repeat it. Keep the style below: a commented header block at the top that says what the script is for and why any non-default choice was made, written in the user's own terms (biology first, flags second).

## Conventions

- One script per run, one output directory per script. Name both after the species and purpose, e.g. `run_Zmays_predict.sh` -> `results/Zmays_v1/`.
- **Keep logs outside the output directory** (a sibling `logs/` folder). `predict.sh` refuses to start if a fresh output directory already contains anything besides `.state`, and a log file counts.
- Absolute paths, `set -euo pipefail`, output tee'd to a log.
- Log the version with `genecad --version`. Do not use `pip` (uv environments have no pip; `pip` can resolve to a conda install and abort the script under `pipefail`).
- Set `--cpu-workers` explicitly. Don't compute it from `nproc` (it reports 1 where `OMP_NUM_THREADS=1`). Log `nproc`, `nproc --all` and `OMP_NUM_THREADS` if the choice needs explaining.
- Set `--gpus` explicitly (for example `--gpus 0`) and say why, especially on shared nodes. Never `--gpus all` without the user's OK.
- Keep defaults implicit unless the user chose them deliberately; comment every non-default flag.
- Paths you cannot see (data on a cluster you aren't logged in to) become clearly marked placeholders, with the command the user can run to fill them (`realpath file.fa`).
- No tokens or API keys in scripts.
- The "Notes" lines are for people. Write them so someone who didn't see the session understands the choices.

## Prediction script (workstation, reserved node, or inside a scheduler job)

```bash
#!/usr/bin/env bash
# run_<Species>_predict.sh
# Purpose : Annotate the <Species> genome (<assembly name/version>) with GeneCAD.
# Author  : <user>      Date: <YYYY-MM-DD>
# Where   : <machine / cluster, GPU, which GPU is used and why>
# Notes   : <why any non-default options were chosen, e.g. "compact genome with
#            short introns -> lowered --min-intron-length to 10">
#           <what the input is: soft-masked? contigs below 8192 bp removed?>
# Expect  : roughly <N> hours on <GPU>; about <N> GB of intermediate files.
set -euo pipefail

GENECAD_ENV=/abs/path/to/genecad_env.sh     # sourced below; activates the environment
FASTA=/abs/path/to/genome.fa                 # fill with: realpath genome.fa
ROOT=/abs/path/to/project
OUT="$ROOT/results/<Species>_v1"             # one FASTA per output directory
LOGDIR="$ROOT/logs"                          # outside $OUT on purpose
SPECIES=<Species>
MODE=plant                                   # plant | animal (experimental)

source "$GENECAD_ENV"                        # or: source /abs/path/to/genecad/.venv/bin/activate
mkdir -p "$OUT" "$LOGDIR"
LOG="$LOGDIR/${SPECIES}_predict_$(date +%Y%m%d_%H%M%S).log"

{
  echo "Started : $(date)"
  echo "Host    : $(hostname)"
  echo "Version : $(genecad --version)"
  echo "CPUs    : nproc=$(nproc) nproc_all=$(nproc --all) OMP_NUM_THREADS=${OMP_NUM_THREADS:-unset}"
  nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
  set -x
  genecad predict \
    -i "$FASTA" \
    -o "$OUT" \
    -s "$SPECIES" \
    -m "$MODE" \
    --gpus 0 \
    --cpu-workers 16
    # Non-default flags go here, one per line, each with a comment saying why.
  set +x
  echo "Finished: $(date)"
} 2>&1 | tee "$LOG"

# Re-running this script resumes an interrupted run (finished steps are skipped).
# Final annotation: $OUT/${SPECIES}_GeneCAD_final.gff
```

If there is no scheduler, start it inside `tmux` or `screen` so a dropped connection doesn't end it:

```bash
tmux new -s genecad
bash run_<Species>_predict.sh        # detach: Ctrl-b then d;  reattach: tmux attach -t genecad
```

## SLURM header (only if the user confirms they use SLURM)

Same body as above, preceded by a scheduler header. Ask for the partition, account, time limit and module names rather than guessing, and add `cd` or absolute paths so it does not depend on where `sbatch` was run.

```bash
#SBATCH --job-name=genecad_<Species>
#SBATCH --partition=<gpu partition>
#SBATCH --account=<account>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=<e.g. 64G>          # frame-aware decoding needs ~0.35 GB per Mb of chromosome
#SBATCH --time=<HH:MM:SS>
#SBATCH --output=logs/%x_%j.out
# module load cuda/12.x ...       # only if the site requires it
```

Create `logs/` before `sbatch`. Multi-GPU on one node: `--gres=gpu:N` and `--gpus all`. If compute nodes have no internet, put the model weights in the Hugging Face cache beforehand.

## Install script

```bash
#!/usr/bin/env bash
# install_genecad.sh
# Purpose : Install GeneCAD into <location> on <machine>.
# Date    : <YYYY-MM-DD>
# Notes   : <why this location (site policy?), why CUDA_HOME is set>
# Expect  : about 10-30 minutes (mamba-ssm and causal-conv1d compile from source). Run in tmux/screen.
set -euo pipefail

INSTALL_ROOT=/abs/path/for/genecad        # asked: default location or a site-required one
export HF_HOME="$INSTALL_ROOT/hf_cache"            # model weights (~5 GB)
export UV_CACHE_DIR="$INSTALL_ROOT/uv_cache"
export UV_PYTHON_INSTALL_DIR="$INSTALL_ROOT/uv_python"

# Build the CUDA extensions with a 12.x toolkit. A default toolkit of 13.x makes PyTorch refuse to build.
# Delete these two lines if the default toolkit is already 12.x.
export CUDA_HOME=/usr/local/cuda-12.9
export PATH="$CUDA_HOME/bin:$PATH"

# conda (base) can interfere with the build: run "conda deactivate" before this script if it is active.
mkdir -p "$INSTALL_ROOT" "$INSTALL_ROOT/logs"
LOG="$INSTALL_ROOT/logs/install_$(date +%Y%m%d_%H%M%S).log"

{
  echo "Started: $(date)"; nvidia-smi | head -4; nvcc --version; gcc --version | head -1
  cd "$INSTALL_ROOT"
  git clone https://github.com/plantcad/genecad.git
  cd genecad
  uv venv
  source .venv/bin/activate
  bash scripts/install_release.sh
  genecad --version
  python scripts/check_install.py          # needs a GPU node
  echo "Finished: $(date)"
} 2>&1 | tee "$LOG"

# Helper for later sessions: source this to activate the environment with the same caches.
cat > "$INSTALL_ROOT/genecad_env.sh" <<EOF
export HF_HOME="$INSTALL_ROOT/hf_cache"
export UV_CACHE_DIR="$INSTALL_ROOT/uv_cache"
source "$INSTALL_ROOT/genecad/.venv/bin/activate"
EOF
```

## Evaluation script

```bash
#!/usr/bin/env bash
# run_<Species>_evaluate.sh
# Purpose : Compare the GeneCAD annotation of <Species> with <reference annotation, version>,
#           and score BUSCO on both annotations with the same settings.
# Notes   : Reference has ~<N> isoforms per gene and GeneCAD gives one transcript per locus, so
#           transcript-level and intron-chain recall have ceilings below 1 (see the notes file).
#           BUSCO version/lineage: <e.g. BUSCO 6.1.0, embryophyta_odb12>. Numbers from other
#           versions or lineages are not comparable.
# Expect  : <N> minutes to hours (BUSCO dominates).
set -euo pipefail
source /abs/path/to/genecad_env.sh

ROOT=/abs/path/to/project
FASTA=/abs/path/genome.fa
REF=/abs/path/reference.gff3                 # filtered only if it holds non-protein-coding features
PRED="$ROOT/results/<Species>_v1/<Species>_GeneCAD_final.gff"
EVAL="$ROOT/results/<Species>_v1_eval"       # outside the prediction folder
mkdir -p "$EVAL" "$ROOT/logs"

# BUSCO 6 writes a log into its current directory, even for --version, so start from a writable
# folder that is also visible inside the container. Use the REAL path (realpath), not a symlink.
cd "$(realpath "$EVAL")"

BUSCO_CMD="busco"                            # or a container, e.g.:
# BUSCO_CMD="apptainer exec --bind $(realpath "$ROOT") $ROOT/containers/busco.sif busco"

# 1. GeneCAD vs reference
genecad evaluate --ref "$REF" --pred "$PRED" --fasta "$FASTA" \
  --busco-cmd "$BUSCO_CMD" --lineage <lineage> --cpu 16 \
  --busco-out "$EVAL/busco_genecad" --output "$EVAL/report_genecad.txt" \
  2>&1 | tee "$ROOT/logs/evaluate_genecad.log"

# 2. Baseline BUSCO for the reference itself: it goes in the --pred slot. Only Section 4 of
#    this report is meaningful (Sections 1-2 compare the reference with itself).
genecad evaluate --ref "$REF" --pred "$REF" --fasta "$FASTA" \
  --busco-cmd "$BUSCO_CMD" --lineage <lineage> --cpu 16 \
  --busco-out "$EVAL/busco_reference" --output "$EVAL/report_reference_baseline.txt" \
  2>&1 | tee "$ROOT/logs/evaluate_reference_baseline.log"
# Drop --busco-cmd/--lineage and add --skip-busco if BUSCO is not wanted.
```

## Questions to settle before filling in a script

Ask these one at a time, in this order of usefulness, skipping what you already know:

1. Where will it run, and is the node shared (which GPU may be used, how many CPU cores are theirs)?
2. Does the cluster use a scheduler, or do they reserve a node and log in? If a scheduler, which one and what are its partition/account/time conventions?
3. Install location: default, or a site-specified path for software, caches and results?
4. Species/clade and assembly; soft-masking; many small scaffolds (filter by length, or `--top-n-contigs`?); plastid/mitochondrial sequences in the file?
5. Anything they know about the genome that affects decoding (very short introns, unusual splice sites): relevant to `--min-intron-length` and `--allow-u12-introns`.
6. Keep partial gene models (`--keep-partial`) or only complete ORFs?
7. Reference annotation for evaluation: what it contains, whether isoforms are marked, and which BUSCO version and lineage their site provides.

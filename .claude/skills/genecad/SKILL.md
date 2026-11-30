---
name: genecad
description: Helps users install, run, evaluate and troubleshoot GeneCAD, the ab initio plant (and experimental vertebrate) genome annotation pipeline built on the PlantCAD2 DNA foundation model. Use whenever the user mentions GeneCAD, `genecad predict`/`evaluate`/`train`, predict.sh, annotating a genome FASTA into GFF3 with PlantCAD, GeneCAD_final.gff, ReelProtein refinement, hybrid/frame-aware decoding, or errors from this pipeline (CUDA OOM, flash-attn/mamba-ssm build failures, interrupted runs, low BUSCO). Use it even if the user only says "annotate my plant genome with a DNA language model" or asks how to run GeneCAD on SLURM, Docker, Apptainer, GH200/TACC Vista or a cloud GPU.
---

# GeneCAD

GeneCAD predicts gene structure (genes, mRNAs, exons, CDS, UTRs) directly from a genome FASTA, with no RNA-seq, protein or alignment evidence. It uses a PlantCAD2 encoder, a modernBERT head and a CRF, followed by sequence-aware decoding, ORF repair and ReelProtein filtering. Output is GFF3. Repo: https://github.com/plantcad/genecad

This skill covers the *user* workflow: install, annotate, evaluate, troubleshoot. It does not cover retraining models (`genecad train` is for reproducing published models, and adding species means editing `src/config.py`).

## How to work with the user

- **The user is the expert on their organism's biology.** You know the software; they know the genome. Intron lengths, ploidy, repeat content, expected gene density, whether a clade is well represented among plants: these are theirs to judge. When a parameter choice depends on biology, ask rather than assume, and explain in plain words what the option does and what changing it trades off. Use the documented defaults when the user has no particular concern.
- **Ask follow-up questions when in doubt.** A few questions up front are cheaper than a failed multi-hour GPU run. Ask only what you cannot infer from the files and environment (check the FASTA, the GPU and the scheduler yourself), and ask them together rather than one at a time.
- **Write bash scripts instead of running GeneCAD commands directly.** The project prefers scripts for record-keeping and reproducibility: a script documents exactly what was run, with which parameters and software version, and can be rerun or shared. See "Running commands for the user" below.
- **Write for humans as well as for yourself.** Explain what you are doing and why in plain language, define jargon (CRF, Viterbi, ORF, BUSCO) the first time the user may not know it, and comment scripts so someone who didn't watch the session can follow them.

## Work out where the user is first

Before suggesting commands, establish three things, because they decide which path is right and wrong guesses waste hours of GPU time:

1. **Hardware and where it runs.** (Check `nvidia-smi` and any scheduler yourself before asking.) GeneCAD needs an NVIDIA GPU (Ampere/Ada/Hopper, at least 16 GB VRAM, CUDA 12.4+; 12.8 recommended) on Linux x86-64 or ARM64 (GH200). A Mac, or any machine without a GPU, cannot run inference. Then the options are an HPC GPU node, or a rented cloud GPU. A CPU-only machine can still do some post-processing steps and evaluation.
2. **Organism.** Ask what species or clade it is and what they already know about its genome (typical intron sizes, compactness, annotation quality of relatives). `-m plant` (default) is for plants including algae. `-m animal` is for vertebrates and is **experimental**; tell the user plainly that its output is not production-ready and needs their own evaluation. There is no model for fungi, bacteria or other clades.
3. **Genome size and goal.** Size drives cost, time and disk (see below). The goal decides whether they need only `predict`, or also `evaluate`.

If the user already has a working install and a command that failed, skip ahead to troubleshooting. Do not re-ask what the error message already answers.

## Routing

| The user wants to... | Read |
|---|---|
| Install GeneCAD (uv, GH200/ARM64, Docker, Apptainer, SLURM, SkyPilot) | `references/install.md` |
| Annotate a genome, tune options, pick a decoder, resume a run, understand outputs | `references/predict.md` |
| Compare to a reference annotation, BUSCO, interpret metrics | `references/evaluate.md` |
| Fix an error or a bad result | `references/troubleshooting.md` |
| Write a reproducible run script | `references/script-template.md` |

Read only the file that matches. The repo's `docs/` folder and README hold the authoritative per-script parameter lists; when a flag is not in these references, check `genecad predict --help` or the matching `docs/*.md` rather than guessing a flag name.

## Further sources

- **GitHub issues:** https://github.com/plantcad/genecad/issues often has fixes the docs lack. For any error not covered in `references/troubleshooting.md`, search there (open and closed) using the error text, e.g. `gh issue list --repo plantcad/genecad --state all --search "<error text>"` or by fetching the page, and summarize relevant threads for the user with links.
- **Model design and training:** the PlantCAD2 paper (https://www.cell.com/cell-genomics/fulltext/S2666-979X(26)00191-6) and the GeneCAD paper (https://www.biorxiv.org/content/10.1101/2025.10.31.685877v4). Use these for questions about how the models work, what they were trained on, and expected performance, and cite them rather than answering from memory.

## The default path

For nearly all users, the whole job is one command inside an activated environment. Put it in a script (see `references/script-template.md`) rather than typing it directly:

```bash
source .venv/bin/activate
genecad predict -i /abs/path/genome.fa -o /abs/path/out -s MySpecies -m plant
```

- `genecad predict` with no arguments annotates a bundled *Arabidopsis thaliana* test. Suggest this as a first smoke test on a new install: it confirms GPU, model download and the pipeline end to end before committing to a large genome.
- The deliverable is `<out>/<species>_GeneCAD_final.gff`. Everything else (`intermediate/`, per-chromosome folders) exists for troubleshooting. Tell users this up front, since the output folder looks intimidating.
- Runs are resumable: re-running the identical command skips finished steps. One output directory belongs to one FASTA; a different genome needs a different `-o`.
- Model weights (~5 GB) download from Hugging Face on first use into `~/.cache/huggingface`. On clusters where compute nodes lack internet, pre-download on a login node (`huggingface-cli download emarro/pcad2-200M-cnet-baseline` and `plantcad/genecad_plant`).

## Things worth saying before the user runs a big job

These are the mistakes that cost people the most, so raise them proactively:

- **Disk.** Intermediates are roughly 50 MB per Mb of genome (hundreds of GB for a 10 Gb genome). Suggest `--clean-intermediates` when disk is tight. It lowers disk use after the run, not the peak.
- **Cost and time.** Throughput is ~17k bp/s on an A100 (about 2 GPU-hours for Arabidopsis, ~34 for maize, ~227 for wheat). Datacenter GPUs (A100/H100) are 3-6x cheaper per Mb than consumer or L4-class cards. Give an estimate when the user names a genome size.
- **Use an allocated GPU node on HPC** for installation and inference, not the login node. The installer picks the PyTorch/CUDA build from the GPU it sees.
- **Many small scaffolds.** Fragmented assemblies are slow; `--top-n-contigs N` annotates only the longest N sequences, which hold most genes. Say that this leaves the rest unannotated.
- **Use absolute paths**, especially with containers, where only the bind-mounted directory is visible inside.
- **Old versions.** GeneCAD v0.1.0 had a bug causing low BUSCO scores. Anyone on v0.1.0 or earlier should upgrade to the current release and re-run.

## Interpreting results honestly

When users share evaluation numbers, report what the metrics mean without overclaiming. Locus-level F1 near 0.73 and BUSCO near 99% are the published Arabidopsis figures; treat large departures from comparable species as a reason to check inputs (wrong `-m`, scaffold-only subset, non-protein-coding features in the reference) before blaming the model. Do not promise a specific accuracy for a user's genome.

## Running commands for the user

- **Default to a script.** For `genecad predict`, `genecad evaluate`, installs and scheduler jobs, write a commented bash script into the user's project (for example `scripts_run/run_<species>_predict.sh`, or wherever they keep job scripts; ask if unsure) using `references/script-template.md`, show it, then run it (or submit it with `sbatch`) once the user is happy. Record the parameters, GeneCAD version and a short note on why non-default options were chosen. Ad-hoc commands are fine for read-only checks and quick diagnostics.
- Prefer short checks before long runs: `nvidia-smi`, `python -c "import torch; print(torch.version.cuda, torch.cuda.is_available())"`, `genecad --help`, and `python scripts/check_install.py` after install.
- Run long jobs in the background or via a scheduler, send output to a log file, and tell the user how to tail the log and how to resume. Do not sit on a foreground command for hours.
- When changing parameters between runs, write a new script (or a clearly named copy) and a new output directory rather than overwriting the old one, so earlier runs stay reproducible.
- Do not delete output or intermediate directories without confirming what will be lost. `predictions_<CHR>/` folders are the GPU-expensive part: keeping them lets later CPU-only re-runs (for example a different `--decoder`) skip the GPU.
- Never ask the user to paste Hugging Face tokens or cloud API keys into chat; point them to `huggingface-cli login` or the provider's config file so they enter it themselves.

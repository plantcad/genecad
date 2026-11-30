# Annotating a genome: `genecad predict`

Authoritative sources: README "Predict", `docs/predict.md`, `docs/hybrid_decode.md`, `docs/fix_orf.md`, `docs/refine.md`. If a flag isn't listed here, run `genecad predict --help`.

## Contents
- Preparing the assembly
- Core command and options
- Choosing a decoder
- Decoding and ORF tuning flags
- Pipeline steps and which need a GPU
- Outputs
- Resuming, re-running and cleaning up
- Running steps individually

## Preparing the assembly

Look at the FASTA before choosing options (or ask the user for these numbers if you can't read it): number of sequences, total size, the largest sequences, whether it is gzipped, and whether it is soft-masked (lowercase repeats).

```bash
# sequence lengths, longest first (plain FASTA; use zcat for .gz)
awk '/^>/{if(n)print n, l; n=substr($1,2); l=0; next}{l+=length($0)}END{print n, l}' genome.fa | sort -k2,2nr | head -30
```

**Many small scaffolds.** Chromosome-scale assemblies often have dozens or hundreds of tiny unplaced scaffolds after the main chromosomes. They slow the run and rarely hold a gene. Two ways to leave them out:

1. `--top-n-contigs N`: annotate only the N longest sequences. Good when each chromosome is in a few major pieces followed by a long tail of tiny ones: count how many sequences are "main" and use that number.
2. Filter by length first. There is no built-in length filter, so make a new FASTA containing only sequences above a threshold (or count how many sequences pass it and use `--top-n-contigs` with that count). **8192 bp is a reasonable threshold** because it matches the 8192-base context window of PlantCAD2/GeneCAD; much shorter sequences are unlikely to contain a complete gene. Filtering can speed up very fragmented genomes considerably.

Either way, the left-out sequences are not annotated, so tell the user, and keep the original FASTA. Ask before filtering: the user knows whether any short sequences matter (for example a known gene on an unplaced scaffold). Chromosome-level assemblies with only a handful of small contigs need neither option; the small ones are processed quickly.

**Soft-masked vs unmasked vs hard-masked.** The GeneCAD docs do not state whether masking matters. A tester ran a soft-masked FASTA (lowercase repeats) with the defaults and got a good annotation, so soft-masked input is fine in practice. Do not claim more than that. For hard-masked input (repeats replaced by N), say the behaviour isn't documented and suggest unmasked or soft-masked input if they have it.

**Organelle and other sequences.** Ask whether plastid/mitochondrial sequences are in the FASTA and whether they want them annotated; the nuclear-gene model is not designed for them.

**Existing output directory.** If `-o` already contains files (for example a `.state` folder and nothing else), the earlier attempt didn't finish or was started for a different FASTA. Look at what's there and ask before deleting; do not reuse a directory for a different genome.

## Core command

```bash
genecad predict -i genome.fa[.gz] -o out_dir -s SpeciesName -m plant
```

| Flag | Meaning | Default |
|---|---|---|
| `-i/--input-fasta` | Genome FASTA (gzip OK). Sequences with no bases are skipped. | bundled Arabidopsis test |
| `-o/--output-dir` | Output directory (one FASTA per directory) | |
| `-s/--species-name` | Prefix for output files | |
| `-m/--mode` | `plant` or `animal` (experimental) | plant |
| `-n/--top-n-contigs` | Only the N longest sequences, or `all` | all |
| `-l/--min-transcript-length` | Drop transcripts shorter than this | 3 |
| `-g/--gpus` | GPU indexes, comma-separated, or `all` | 0 |
| `-b/--batch-size` | Inference batch size | auto-scaled to VRAM, max 35 |
| `-c/--cpu-workers` | CPU workers for GFF export and hybrid decoding | 1 |
| `--max-parallel-chromosomes` | Chromosomes decoded concurrently (RAM-bound, not CPU count) | auto |
| `--model-checkpoint` | Override the GeneCAD head (local `.ckpt` or HF repo). Does **not** change the base model. | set by `-m` |
| `--clean-intermediates` | Delete large intermediates as the run proceeds | off |

Practical advice:
- Without `-o`, results go to `./genecad_result/<species>_predictions` relative to the current directory. Always give `-o`.
- Raise `--cpu-workers` on machines with spare cores; export and hybrid decoding are CPU-bound and the default of 1 is slow on big genomes. Choose the number from the cores the user may use. Do not take it from `nproc`: where `OMP_NUM_THREADS=1` is set (common on HPC) `nproc` prints 1 even on a 64-core node. `nproc --all` shows the hardware count; on shared nodes ask how many cores are theirs.
- Default is one GPU (index 0). If the node has several, do not pass `--gpus all` unless the user confirms the others are free; check `nvidia-smi` for other people's processes and pass explicit indexes (`--gpus 0`).
- Throughput guide: ~17k bp/s on an A100, ~50k bp/s observed on one H200 (one user's run). GPU prediction processes each sequence per strand; logs show per-strand timestamps rather than an overall ETA, so estimate from sequence lengths.
- Memory: frame-aware decoding needs ~0.35 GB RAM per Mb of chromosome, plain/hybrid ~0.05 GB. `--max-parallel-chromosomes auto` accounts for this; override only if the user knows their RAM. If even one chromosome is estimated to exceed RAM it runs one at a time with a warning, which does not guarantee it fits.
- Multi-GPU: `--gpus all` (or `0,1`). With fewer chromosomes than GPUs, long chromosomes are split into windows across GPUs.
- Base and head models are a **matched pair**. Only change `--model-checkpoint` for a head trained on the base model that `-m` selects; otherwise results are garbage.
- Legacy models (`genecad-pc2-small/large/cnet`) are not recommended for new work.

| Mode | Organisms | Base model | Head |
|---|---|---|---|
| `plant` | Angiosperms (also fine for gymnosperms, ferns, mosses, algae per the troubleshooting guide) | `emarro/pcad2-200M-cnet-baseline` | `plantcad/genecad_plant` |
| `animal` | Vertebrates, experimental (invertebrates even more so) | `emarro/pcad2_vert_small` | `plantcad/genecad_animal` |

## Choosing a decoder (`--decoder`)

Per-base predictions are turned into gene models by Viterbi decoding.

- `hybrid` (**default**, recommended): original 5-state Viterbi per chromosome, then frame-aware decoding only around genes that need it (transcripts ORF repair couldn't fix are re-decoded locally; same-strand neighbours spanned by one frame-aware transcript are merged, up to `--merge-max-gap`, default 20,000 bp).
- `frame-aware`: whole-chromosome frame-aware decoding (the v0.5.0 default). Enforces ATG start, stop codon end, in-frame splicing and no in-frame stop, but can create loci made of tiny ORFs and split long genes into several ORFs. Slower and more RAM-hungry.
- `plain`: 5-state Viterbi only, ignores the genome sequence. Use for comparison/debugging. (`--no-frame-aware` is deprecated; use `--decoder plain`.)

Unless the user has a reason, leave it on `hybrid`.

## Decoding and ORF tuning flags

Defaults suit most plant genomes. Suggest changes only for a stated symptom.

| Flag | Use when |
|---|---|
| `--min-intron-length` (20) | Compact genome with genuinely short introns -> lower it. Guards against inventing tiny introns to skip a stop codon. |
| `--min-coding-run-length` (9), `--exon-length-strictness` (16) | Penalise very short coding runs next to introns. 0 for the first disables the penalty; strictness 0 removes it, larger values approach a hard floor. |
| `--allow-u12-introns` | User specifically wants AT-AC introns. Roughly doubles intron states and slows decoding. Rare in practice. |
| `--orf-max-shift` (300) | Max nt a start/stop codon may move during ORF repair. 0 disables repair. Repair never changes exon structure. |
| `--keep-partial` | Keep transcripts that can't be made a valid ORF (flagged `partial=true`). Off by default; the final GFF otherwise has complete ORFs only. |
| `--merge-max-gap` (20000) | Hybrid gene-merging distance. |
| `--allow-missing-predictions` | Prediction files were deleted and the user does *not* want them regenerated (needs GPU otherwise). Partial genes then stay as they are and skip merging. |

## Pipeline steps

1. Prepare FASTA -> zarr (`extract_fasta.py`); optional manifest (`create_manifest.py`)
2. **Predict bases (GPU)** (`predict.py`)
3. Detect intervals: CRF + Viterbi (`detect_intervals.py`)
4. Export GFF (`export_gff.py`)
5. Filter raw GFF: drops fragmented/very short models (`filter_raw_gff.py`)
6. Merge per-chromosome GFFs (`merge_gff.py`)
7. ORF repair (`fix_orf.py`); hybrid decoding with `--decoder hybrid` (`hybrid_decode.py`)
8. **Refine with ReelProtein (GPU)** (`refine.py`): filters models unlikely to encode functional proteins, merges fragments

Steps 2 and 8 need a GPU; the rest are CPU, so with limited GPU time the CPU steps can be run elsewhere after transferring intermediates.

## Outputs

```
<out>/
├── <species>_GeneCAD_final.gff      <- USE THIS (works in IGV, JBrowse2, Apollo)
├── intermediate/                    <- raw / orf / hybrid GFFs, orf_report.tsv
├── <CHR>/                           <- per-chromosome zarr, predictions_<CHR>/, GFFs
└── .state/                          <- run identity + manifests; keep when moving results
```

`*_raw.gff` is before ORF repair; `*_orf.gff` may contain `partial=true` transcripts; `*_hybrid.gff` is the input to refinement. Only the final GFF is a deliverable. `intermediate/*_orf_report.tsv` explains what ORF repair did to each transcript, which is the place to look when a specific gene looks wrong.

## Resuming, re-running and cleaning up

- Re-run the **identical** command after any interruption (time limit, Ctrl-C, OOM). Finished steps are skipped.
- Steps are redone automatically when their options change: per-chromosome decoding after a change of `--mode`, `--min-transcript-length` or frame-aware options; ORF repair after `--orf-max-shift`, `--keep-partial` or `--decoder`; hybrid after its own options. The merged GFF is rebuilt each run and replaces the old one only if it changed.
- The input FASTA's identity is stored in `.state/input_fasta.json`; a changed FASTA is detected even if size and mtime match. Output dirs without this file (older versions) cannot be verified: use a fresh directory.
- Changing model weights, tokenizer, dtype, window settings or PyTorch version can invalidate prediction checkpoints: use a new output directory when changing models.
- Interrupted mid-prediction: a half-written `<CHR>/predictions_<CHR>/` may remain. Delete that one folder, then re-run. To redo a chromosome entirely, delete its whole directory.
- Clean-up: delete whole sequence/interval zarr directories, never individual files inside them (not auto-repaired). Keep the FASTA, `.state` and all GFFs. Keep `predictions_<CHR>/` if later CPU-only re-runs (e.g. another `--decoder`) are possible; without them the GPU prediction is repeated.
- `--clean-intermediates` deletes sequence/interval files per chromosome after decoding and prediction files after the final GFF. All GFFs are kept; afterwards a re-run does nothing, and re-decoding with different options would need the GPU again.

## Running steps individually

The pipeline is also available as separate scripts (`scripts/*.py`, one `docs/*.md` page each). Reach for this only for debugging or to split CPU and GPU work across machines. Per-chromosome steps accept `--manifest` (from `create_manifest.py`) to loop over all chromosomes. Within `predict.py`: `--window-size` 2048-8192 (default 8192), `--stride` best at half the window (default 4096), `--dtype` bfloat16 by default.

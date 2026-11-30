# Evaluating predictions: `genecad evaluate`

Authoritative source: README "Evaluate". Use this when the user has a reference annotation and wants to know how good a GeneCAD run is.

## Command

```bash
genecad evaluate \
  --ref   reference.gff3 \
  --pred  out/MySpecies_GeneCAD_final.gff \
  --fasta genome.fa \
  --output report.txt
```

| Flag | Purpose |
|---|---|
| `--ref`, `--pred`, `--fasta` | Reference GFF3, predicted GFF3, genome FASTA (needed for splice-site analysis and BUSCO) |
| `--lineage` | BUSCO lineage (default `embryophyta_odb10`: change it for non-plants or narrower clades) |
| `--cpu` | BUSCO CPUs (default 32; lower it on small machines) |
| `--busco-out` | BUSCO output dir (default `busco_eval/`) |
| `--skip-busco` | Skip Section 4 entirely |
| `--busco-cmd`, `--busco-env`, `--busco-activate-script` | Point at an existing BUSCO (explicit path, conda env name default `busco-5.5.0`, or an activate script on HPC) |
| `--auto-install-busco`, `--fix-busco-env` | Create or repair the conda env for BUSCO |

## Prepare the inputs first

The evaluator compares **sorted, protein-coding genes only**. A reference with ncRNA, pseudogenes, transposable-element genes, or other feature types will deflate precision and recall for reasons unrelated to GeneCAD. Check what feature types the reference contains and filter to protein-coding genes and their components before running. Also confirm the sequence names in the reference and prediction match the FASTA (e.g. `Chr1` vs `1`).

## BUSCO

BUSCO is optional and slow. Decide in this order: already on PATH (auto-detected) -> `--busco-cmd`/`--busco-activate-script` -> conda env via `--busco-env` (+ `--auto-install-busco`) -> `--skip-busco`. For `--augustus` runs, `AUGUSTUS_CONFIG_PATH` must point to a writable copy of the config directory. A prediction subset (e.g. `--top-n-contigs`) will show low BUSCO simply because genes are missing from the evaluated FASTA/GFF: say so rather than reading it as model failure.

## Reading the report

| Section | Meaning |
|---|---|
| 1. CDS-based (UTRs ignored) | CDS-exon, locus and transcript precision/recall/F1. A locus is correct if its CDS chain matches *any* reference isoform; transcript level needs exact isoform match. In the Arabidopsis example GeneCAD output has one transcript per locus, so transcript recall is lower than locus recall when the reference has many isoforms. |
| 2. Full exon (with UTRs) | Base, intron (exact donor/acceptor pair) and intron-chain levels. Base recall is limited by UTR annotation conventions. |
| 3. Splice sites | Share of canonical GT-AG, semi-canonical GC-AG, non-canonical introns. Expect ~98.5% / 1.5% / ~0%. |
| 4. BUSCO | Complete / fragmented / missing. Arabidopsis reference: C:99.1%. |
| 5. Site-level | TIS/TTS (start/stop) and donor/acceptor TP/FP/FN. |

Published reference point (Arabidopsis, locus level): precision 0.757, recall 0.712, F1 0.734. The walnut chr1 reproduction in the README targets the same locus-level numbers (P 0.7571, R 0.7120, F1 0.7338); a reproduction that lands far from these suggests a setup problem.

How to interpret differences:
- High precision, lower recall at locus level is typical; a reference annotation also contains genes with RNA-seq-only support that an ab initio model may legitimately miss.
- A "false positive" may be a real gene absent from the reference. Many reference annotations are incomplete, so low precision is not proof of bad calls.
- Compare runs only when the reference, filtering and BUSCO lineage are held constant.

## Related, less common tools

- `genecad summarize summarize_training_dataset --input .../train.zarr`: statistics of a *training* split (class balance, masking, terminal codons). Only relevant to people building training data.
- Masked Motif Logistic Regression (`docs/masked_motif_logistic_regression.md`): scores whether each transcript looks like a functional protein-coding gene from PlantCAD zero-shot motif scores; useful to rate gene models from any annotation pipeline or choose high-confidence training genomes. Point users to that doc rather than improvising.

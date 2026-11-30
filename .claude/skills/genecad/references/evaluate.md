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

Inspect the reference GFF before running (read-only commands; ask the user to run and paste them if you can't see the file):

```bash
cut -f3 reference.gff3 | grep -v '^#' | sort | uniq -c | sort -nr     # feature types and counts
cut -f1 reference.gff3 | grep -v '^#' | sort -u | head -40            # sequence names
grep -c '^>' genome.fa                                                 # compare names with the FASTA
```

- The README says the evaluator compares protein-coding genes. A reference that also holds ncRNA, pseudogenes or transposable-element genes will deflate precision and recall for reasons unrelated to GeneCAD, so filter those out. What to do depends on the file: ask the user which feature types are protein-coding in their annotation.
- Some references need no filtering. A Phytozome-style GFF3 with only gene, mRNA, CDS and UTR features worked as-is, because `scripts/evaluate.py` rebuilds exons from CDS and UTRs and only reads gene/mRNA/CDS/exon/UTR features. Check that no gene lacks CDS (those can never be found); do not tell the user to filter when the file is already clean.
- Whether the input must be sorted is unclear from the docs; `evaluate.py` appears to sort internally. Sort only if the evaluation complains.
- Sequence names in the reference, prediction and FASTA must match (`Chr1` vs `1`).

## Isoforms change what the numbers mean

GeneCAD reports one transcript per locus. Many reference annotations list several isoforms per gene (for example ~1.9 transcripts per gene). So:

- **Transcript-level and intron-chain recall have a ceiling well below 1.0**, roughly the number of predicted transcripts (or intron chains) divided by the number in the reference. A user who reads 0.24 as failure may just be hitting a ceiling of 0.32. The report prints both counts: compute the ceilings yourself and show them next to the observed recall.
- **Locus-level recall** is the fairer headline, and is itself capped by predicted loci / reference loci. Report that cap too.
- The cap is part of the reading, not an excuse. Fewer genes called than the reference lists still means real or apparent misses; whether those are model misses or weakly supported reference models needs separate investigation (for example, length, single- vs multi-exon, repeat overlap of the unmatched reference genes). Offer that analysis; do not assert a cause.
- If the reference marks a primary isoform (Phytozome uses `longest=1`), reducing the reference to one transcript per gene gives a cleaner comparison. The same isoforms inflate the reference's BUSCO "Duplicated" figure.

## BUSCO

BUSCO is optional and slow. It runs in transcriptome mode on transcripts from `--pred` **only**: the reference is not scored. For a fair baseline, run `genecad evaluate` a second time with the reference GFF in the `--pred` slot (only Section 4 is meaningful in that run; Sections 1-2 will read 1.0000 as a self-comparison) using the same lineage, BUSCO version and mode. Compare *Complete* and *Missing*, not Single vs Duplicated, if the reference has isoforms.

Decide how to run BUSCO in this order: already on PATH (auto-detected) -> `--busco-cmd`/`--busco-activate-script` -> conda env via `--busco-env` (+ `--auto-install-busco`, which assumes BUSCO 5.5.0) -> `--skip-busco`. Ask the user what their site provides; the README's example paths (`/programs/busco-5.5.0`) are one site's layout and may not exist on theirs.

- **Versions and lineages are not comparable.** BUSCO 5.x with `*_odb10` lineages and BUSCO 6.x with `*_odb12` give different numbers, as do genome, transcriptome and protein modes. Use one setting for every annotation you compare, and say which in the report. Set `--lineage` to match (default `embryophyta_odb10`).
- **BUSCO in a container (common on HPC):** pass the container command through `--busco-cmd`, for example
  `--busco-cmd "apptainer exec --bind /real/path/to/workdir busco.sif busco"`.
  Bind the **real path** (`realpath`), because on some systems `/workdir` is a symlink to another path and binding the symlink leaves the directory read-only or invisible inside the container.
- BUSCO 6 opens a log file in its current directory even for `--version`. `evaluate.py`'s readiness check runs in the directory you launched from, so in a container it fails with `[Errno 30] Read-only file system` unless that directory is bound and writable. In the run script, `cd` into a bound, writable folder (for example the report folder, using its real path) before calling `genecad evaluate`.
- For `--augustus` runs, `AUGUSTUS_CONFIG_PATH` must point to a writable copy of the config directory.
- A prediction subset (e.g. `--top-n-contigs`) shows low BUSCO simply because genes are missing from the evaluated FASTA/GFF: say so rather than reading it as model failure.

## Reading the report

| Section | Meaning |
|---|---|
| 1. CDS-based (UTRs ignored) | CDS-exon, locus and transcript precision/recall/F1. A locus is correct if its CDS chain matches *any* reference isoform; transcript level needs exact isoform match. In the Arabidopsis example GeneCAD output has one transcript per locus, so transcript recall is lower than locus recall when the reference has many isoforms. |
| 2. Full exon (with UTRs) | Base, intron (exact donor/acceptor pair) and intron-chain levels. Base recall is limited by UTR annotation conventions. |
| 3. Splice sites | Share of canonical GT-AG, semi-canonical GC-AG, non-canonical introns. Expect ~98.5% / 1.5% / ~0%. |
| 4. BUSCO | Complete / fragmented / missing. Arabidopsis reference: C:99.1%. |
| 5. Site-level | TIS/TTS (start/stop) and donor/acceptor TP/FP/FN. |

Published reference point (Arabidopsis, locus level): precision 0.757, recall 0.712, F1 0.734. One tester's woodland strawberry result against a Phytozome reference had locus precision 0.761 but recall 0.551 (about 24.6k genes predicted vs 34.0k in the reference), with BUSCO completeness about 99% for both annotations: conserved genes were found equally well, and the gap sat in less-conserved genes. Species differ, so use this only as an example of reading the numbers. The walnut chr1 reproduction in the README targets the same locus-level numbers (P 0.7571, R 0.7120, F1 0.7338); a reproduction that lands far from these suggests a setup problem.

How to interpret differences:
- High precision, lower recall at locus level is typical; a reference annotation also contains genes with RNA-seq-only support that an ab initio model may legitimately miss.
- A "false positive" may be a real gene absent from the reference. Many reference annotations are incomplete, so low precision is not proof of bad calls.
- Compare runs only when the reference, filtering and BUSCO lineage are held constant.

## Related, less common tools

- `genecad summarize summarize_training_dataset --input .../train.zarr`: statistics of a *training* split (class balance, masking, terminal codons). Only relevant to people building training data.
- Masked Motif Logistic Regression (`docs/masked_motif_logistic_regression.md`): scores whether each transcript looks like a functional protein-coding gene from PlantCAD zero-shot motif scores; useful to rate gene models from any annotation pipeline or choose high-confidence training genomes. Point users to that doc rather than improvising.

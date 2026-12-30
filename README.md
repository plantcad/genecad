<div align="center">

# GeneCAD: Plant Genome Annotation with a DNA Foundation Model

![](https://img.shields.io/badge/version-0.7.0-blue)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![CI](https://github.com/plantcad/genecad/actions/workflows/ci.yaml/badge.svg)](https://github.com/plantcad/genecad/actions/workflows/ci.yaml)
[![bioRxiv](https://img.shields.io/badge/bioRxiv-10.1101/2025.10.31.685877-b31b1b.svg)](https://doi.org/10.1101/2025.10.31.685877)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg?logo=python&logoColor=white)](https://www.python.org)
[![Release Wheel](https://img.shields.io/badge/Install-GitHub%20Release%20Wheel-orange)](#step-1-download-and-install)
[![Docker](https://img.shields.io/badge/Install-Docker-blue?logo=docker)](#using-docker)
[![GeneCAD Downloads](https://img.shields.io/github/downloads/plantcad/genecad/total?label=GitHub%20downloads)](https://github.com/plantcad/genecad/releases)
[![HF Downloads](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fplantcad%2Fgenecad%2Fmain%2F.github%2Fbadges%2Fhf-downloads.json)](https://huggingface.co/plantcad/models)


GeneCAD is an *ab initio*, end-to-end genome annotation pipeline.
It leverages the DNA foundation model [PlantCAD2](https://doi.org/10.1101/2025.10.31.685877),
along with a modernBERT encoder and a conditional random field (CRF), to
predict gene structure directly from FASTA assemblies, without the need for additional
transcriptomic or proteomic information or direct sequence alignment.

GeneCAD predictions are returned in a standardized [GFF3 format](http://www.ensembl.org/info/website/upload/gff3.html)
and can be further refined using [ReelProtein](https://onlinelibrary.wiley.com/doi/10.1111/tpj.70483).
Currently, both plant and vertebrate models are available.

</div>

> [!NOTE]
> **v0.4.0**: This version adds sequence awareness to enforce canonical motifs for start/stop
> codons and donor/acceptor splice sites, and enforces minimum intron/exon feature lengths.
> Full details available in the [release notes](https://github.com/plantcad/genecad/releases/tag/v0.4.0).

> [!WARNING]
> A significant problem was identified in GeneCAD v0.1.0 which caused low BUSCO scores. Please update to
> v0.2.0 or later for the best results.

<details><summary>More info</summary>


We identified a significant problem in previous versions regarding missing BUSCO genes
(thank you [MaizeGDB](https://www.maizegdb.org/) team for alerting us!). The model was failing
because of inconsistencies in the model's training data and limitations in the previous
architecture. These problems have since been identified and fixed. If you downloaded GeneCAD
v0.1.0 or earlier, we recommend installing the latest version and re-running all predictions.
</details>


## Table of Contents
* [Quick Start](#quick-start)
* [Available Models](#available-models)
* [Advanced Usage](#advanced-usage)
  * [Train](#train)
  * [Predict](#predict)
  * [Evaluate](#evaluate)
  * [Summarize](#summarize)
  * [Masked Motif Logistic Regression](#masked-motif-logistic-regression)
* [Troubleshooting](#troubleshooting)
* [Citation](#citation)
* [Development](#development)

---

## Quick Start

#### Prerequisites

GeneCAD requires an NVIDIA GPU with a CUDA driver. Therefore, it cannot typically
be run on Macs. Linux x86-64 and ARM64 (GH200) are supported.
The installer selects native dependencies for the host architecture.

<details><summary>Detailed Requirements</summary>

| Requirement  | Minimum             | Recommended   | Notes                                                                  |
|--------------|---------------------|---------------|------------------------------------------------------------------------|
| OS           | Linux x86-64 or ARM64 | —           | See [GH200 setup](docs/tacc_vista.md) for ARM64 requirements             |
| GPU          | NVIDIA Ampere/Ada/Hopper/Blackwell, ≥ 16 GB VRAM | A100 / H100 | e.g. RTX 3090/4090, RTX A6000 or RTX 6000 Ada. Blackwell (B200/GB200, RTX PRO 6000) needs the installation below, which selects newer PyTorch and Mamba builds for it. Older architectures (Turing, e.g. Quadro RTX 6000, T4; Volta, e.g. V100) are not supported (untested; the models run in bfloat16). FlashAttention 2 is installed automatically and must be importable, because the PlantCAD2 backbone code imports it. The GeneCAD head uses it on Ampere or newer GPUs and otherwise PyTorch SDPA attention (slower, results differ only by bfloat16 rounding; force it with `GENECAD_ATTENTION=sdpa`) |
| CUDA         | 12.4                | 12.8          | Must match the PyTorch build: 2.7.1, or 2.9.1 on Blackwell              |
| CUDA toolkit | 12.x (`nvcc`)       | 12.8          | Needed once at install to compile mamba-ssm/causal-conv1d; CUDA 13 is not supported. Not needed for containers, or on Blackwell, where prebuilt wheels are used |
| glibc        | 2.32                | —             | e.g. Ubuntu ≥ 22.04, RHEL/Rocky ≥ 9. Older systems (RHEL/Rocky 8): use the container image |
| Python       | 3.12                | 3.12          | Managed automatically by `uv`                                          |
| Disk         | ~20 GB free         | —             | Model weights cached in `~/.cache/huggingface`                         |
| Hugging Face | Internet access     | Account login | Login only needed for rate limits, gated repos, or private checkpoints |

</details>


<details><summary>Throughput on Different GPUs</summary>

Observed GeneCAD inference throughput on different GPUs. Datacenter-class GPUs (A100/H100) are 3–6× more cost-efficient per megabase than consumer development GPUs.

| Provider | Instance            | Throughput (bp/s) | Cost ($/hr) | Cost per Mbp ($) |
|----------|---------------------|-------------------|-------------|------------------|
| GCE      | g2-standard-32 / L4 | 4,063             | 1.7344      | 0.1186           |
| Lambda   | gpu_1x_a100_sxm4    | 17,687            | 1.2900      | 0.0202           |
| Lambda   | gpu_1x_h100_pcie    | 22,020            | 2.4900      | 0.0314           |
| Lambda   | gpu_2x_h100_sxm5    | 34,290            | 6.3800      | 0.0517           |

Estimated cost for common reference plant genomes (using Lambda A100 at $0.0202/Mbp):

| Genome                      | Length (Mbp) | GPU Hours | Cost ($) |
|-----------------------------|--------------|-----------|----------|
| *Arabidopsis thaliana*      | 120          | 2.12      | 2.42     |
| *Zea mays* (corn)           | 2,182        | 34.27     | 44.04    |
| *Hordeum vulgare* (barley)  | 4,224        | 66.34     | 85.32    |
| *Triticum aestivum* (wheat) | 14,577       | 227.00    | 294.46   |

</details>


#### Download and Install

Recommended installation uses [uv](https://docs.astral.sh/uv/) for environment management.
For other installation options see [Alternative Installation Methods](docs/alternative_installation_methods.md)
Docker/Singularity/Apptainer container images are available and may be useful when working on HPCs or in the cloud.

**GH200 / ARM64:** load CUDA 12.8 and a compatible C++ compiler, then use the
same installation command below. The first run compiles native CUDA extensions;
subsequent installations reuse cached wheels. See [GH200 setup](docs/tacc_vista.md).

**Blackwell (B200, RTX PRO 6000):** use the same installation command below;
the installer reads the GPU's compute capability and installs PyTorch 2.9.1 with
prebuilt mamba-ssm and causal-conv1d wheels, which are the ones carrying sm_100
and sm_120 kernels. No CUDA toolkit is needed. Override the detection with
`GENECAD_GPU_ARCH=blackwell` or `=default`; when installing from a source
checkout with `uv sync`, select the `torch-blackwell` and `mamba-blackwell`
extras instead of `torch` and `mamba`, or use the `-blackwell` container tags.
Those wheels are x86-64 only; ARM Blackwell (GB200) is untested.

> [!IMPORTANT]
> Run installation and inference on an allocated GPU node when using an HPC.
> Native installs compile CUDA extensions and need a CUDA 12.x toolkit (`nvcc`,
> e.g. `module load cuda/12.8`) and glibc ≥ 2.32; the installer checks both.
> If either is unavailable, use the container image, which needs only an NVIDIA
> driver. ARM64 CPU build nodes can use `--skip-gpu-check`, followed by validation on a GPU node.

```bash
# Download the GeneCAD repository
git clone https://github.com/plantcad/genecad.git
cd genecad

# Create a virtual environment and install GeneCAD
uv venv
source .venv/bin/activate
bash scripts/install_release.sh
```

#### Predict gene models

**Run a test example:**
Running the prediction pipeline with no argument downloads and annotates
_Arabidopsis thaliana_ as a test.
```bash
genecad predict
```

**Annotate your own genome:**

For a complete list of options, including multi-GPU
support, see [Advanced Usage - Prediction](#predict)

```bash
genecad predict \
  -i /path/to/genome.fa #Assembly fasta to be annotated \
  -o /path/to/output_dir #Directory for output files \
  -s species_name #Name of species \
  -m plant #choose model: plant or animal
```

> [!TIP]
> Large genomes leave a lot of intermediate data: about 50 MB of prediction files per Mb of
> genome, so several hundred GB for a 10 Gb genome. If the disk may fill up, add
> `--clean-intermediates`. It is off by default and keeps all GFF files; see
> [Advanced Usage - Prediction](#predict).

#### Output

The result is one GFF3 file at the top of the output directory:

`[species_name]_GeneCAD_final.gff`

Use this file. It works with other software such as **IGV**, **JBrowse2** or **Apollo**.
Everything else is an intermediate file, kept in `intermediate/` and in one folder per
chromosome, for troubleshooting. See [Outputs](#outputs-1) for the full list.

#### Evaluate prediction output

The evaluation pipeline is an optional step to compare GeneCAD predictions to an existing set of
genome annotations. Metrics include CDS recall, splice site motif distribution, and BUSCO scores.
See [Evaluate](#evaluate) for more details.

```bash
genecad evaluate \
  --ref   /path/to/reference.gff3 \
  --pred  /path/to/[species_name]_GeneCAD_final.gff \
  --fasta /path/to/genome.fa \
  --output report.txt
```

---

## Available Models

GeneCAD provides two pre-trained models for different taxonomic groups.
Both are downloaded automatically from Hugging Face on first run and cached
in `~/.cache/huggingface`. Internet access is required on the first run.

> [!TIP]
> Each GeneCAD model uses a pre-trained PlantCAD2 model as its base. The base and
> head models are NOT interchangeable - always use the pairs indicated by the table below.

| Mode (`-m`)                 | Organism type         | Base model                                                                                  | GeneCAD head                                                                |
|-----------------------------|-----------------------|---------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------|
| `plant` *(default)*         | Plants (Angiosperms)  | [`emarro/pcad2-200M-cnet-baseline`](https://huggingface.co/emarro/pcad2-200M-cnet-baseline) | [`plantcad/genecad_plant`](https://huggingface.co/plantcad/genecad_plant)   |
| `animal` **(EXPERIMENTAL)** | Animals (Vertebrates) | [`emarro/pcad2_vert_small`](https://huggingface.co/emarro/pcad2_vert_small)                 | [`plantcad/genecad_animal`](https://huggingface.co/plantcad/genecad_animal) |

> [!WARNING]
> The current animal model is experimental and has been released as part of ongoing
> development. We do not consider the resulting annotations to be production-ready at
> this time and strongly suggest that users apply their own evaluation and refinement
> if they wish to use the animal model.

### Legacy Models

<details><summary>Legacy Models</summary>

The following models are older versions and are not preset mode options in the `genecad predict` CLI: these model paths
must be specified directly. **We do not recommend using them for new predictions or analysis**: we provide them for backwards
compatibility and comparison purposes.

| Model name          | Organism type | Base model                                                                                                    | GeneCAD head                                                                                                    |
|---------------------|---------------|---------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------|
| `genecad-pc2-small` | Plants        | [`kuleshov-group/PlantCAD2-Small-l24-d0768`](https://huggingface.co/kuleshov-group/PlantCAD2-Small-l24-d0768) | [`plantcad/GeneCAD-l8-d768-PC2-Small`](https://huggingface.co/plantcad/GeneCAD-l8-d768-PC2-Small)               |
| `genecad-pc2-large` | Plants        | [`kuleshov-group/PlantCAD2-Large-l48-d1536`](https://huggingface.co/kuleshov-group/PlantCAD2-Large-l48-d1536) | [`plantcad/GeneCAD-l8-d768-PC2-Large`](https://huggingface.co/plantcad/GeneCAD-l8-d768-PC2-Large)               |
| `genecad-pc2-cnet`  | Plants        | [`emarro/pcad2-200M-cnet-baseline`](https://huggingface.co/emarro/pcad2-200M-cnet-baseline)                   | [`plantcad/GeneCAD-pcad2-200M-cnet-baseline`](https://huggingface.co/plantcad/GeneCAD-pcad2-200M-cnet-baseline) |

</details>

### Pre-downloading models (recommended for clusters without internet on compute nodes)

```bash
# Optional: log in if Hugging Face rate-limits anonymous downloads
huggingface-cli login

# Download the desired base and head model (~5 GB, cached in ~/.cache/huggingface)
huggingface-cli download emarro/pcad2-200M-cnet-baseline
huggingface-cli download plantcad/genecad_plant
```

Run these on the login node (which has internet access). When you
then run `genecad predict` on a compute node, the weights are loaded
from the local cache without any download.

---

## Advanced Usage

### Train

The training pipeline is useful for reproducing the training methodology for the GeneCAD models.
It can be run using either the command line interface `genecad train`
or the script `train.sh`. Both methods use the same set of options

For plants, the default preset (`--preset revision`) reproduces the published model `plantcad/genecad_plant`
(condition M of the 2026 revision): eight species, the MMLR gene selection, the shared initial weights for
seed 11 and 1,753 optimizer steps. The species configuration, gene list and initial weights are downloaded
from [plantcad/genecad_revision_models](https://huggingface.co/plantcad/genecad_revision_models) at a fixed
commit. Genomes and annotations are not downloaded; prepare them as described in that repository's
`training_inputs/README.md` and pass the two folders:

```bash
genecad train --plant-input-dir /path/to/fasta --plant-gff-dir /path/to/gff --gpus all
```

To reproduce the training data exactly, first build the windows of condition U (all genes) with
`--exclude-genes none --prepare-only yes`, then pass that run's `pipeline/transform/windows.zarr` to
`--windows-from`, so that every condition is trained on the same windows. Use `--preset legacy` for the
earlier five-species pipeline.

For controlled comparisons of training-data selections, the lower-level Python
scripts also support exclusion masks, a shared window set, shared initialization,
and fixed optimizer updates. See [Paired training comparisons](docs/training_protocol.md).

> [!NOTE]
> At the current time, the training pipeline is not set up to add arbitrary new species for fine-tuning
> or retraining GeneCAD models. To add new species to the training pipeline, modify the train.sh script and add
> a new SpeciesConfig to src/config.py

#### Command line usage

```bash
genecad train [OPTIONS]
```
* `--domain` `-m` - Training domain. Options: plant, animal (Default: plant)
* `--output` `o` - Output directory for checkpoints and logs (Default: genecad_result/training/<domain>)
* `--run-name` `r` - WandB run name (Default: genecad-plant-multispecies)
* `--project` `p` - WandB project name (Default: genecad)
* `--gpus` `-g` - Comma-separated list of GPU IDs to use, or "all" to use all available GPUs (Default: 1)
* `--batch-size` `b` - Training batch size per GPU (Default: 4)
* `--effective` `e` - Effective batch size (Default: 384)
* `--lr` `-l` - Learning rate (Default: 2e-4)
* `--gff-parallel` - Number of parallel workers for GFF extraction by species (Default: 1)
* `--window-size` - Training window size (Default: 8192)
* `--intergenic-proportion` - Proportion of training window that are intergenic (Default: 0.15)
* `--base-frozen` - Freeze base encoder during training. Options: yes, no (Default set by domain)
* `--auto-class-weights` - Compute class weights from training set before training. Options: yes, no (Default: no for the revision preset, yes otherwise)
* `--label-qc` - Run split/label QC before training. Options: yes, no (Default: yes)
* `--min-non-intergenic-ratio` - Fails run if the proportion of non-intergenic tokens is less than this amount (Default: 0.01)
* `--min-core-class-tokens` - Fails run if any core classes have fewer than this many tokens (Default: 100)
* `--base-model` - Overrides the base PlantCAD model set by `--domain`
* `--preset` - Plant training preset. Options: revision, legacy (Default: revision)
* `--plant-input-dir` / `--plant-gff-dir` - Folders with the plant FASTA and GFF3 files (required by the revision preset)
* `--exclude-genes` - TSV of genes (`species_id`, `gene_id`) masked from training, or `none` (Default: the revision M list)
* `--windows-from` - Reuse the windows of an earlier run instead of sampling new ones
* `--initial-state` - Shared initial weights (Default: the revision seed's weights)
* `--seed` - Training seed; the revision preset provides weights for 11, 22 and 33 (Default: 11)
* `--max-steps` - Number of optimizer steps (Default: 1753 for the revision preset)
* `--base-encoder-revision` - Revision of the PlantCAD2 base model (Default: the revision preset's fixed commit)
* `--prepare-only` - Stop after the training data are built. Options: yes, no (Default: no)
* `--animal-input-dir` - Source directory for animal FASTA files (Default: <output>/pipeline/data/animal/fasta/training)
* `--animal-gff-dir` - Source directory for animal GFF files (Default: <output>/pipeline/data/animal/gff/training)
* `--hf-upload-repo` - Upload artifacts to this HuggingFace repo (Default: None)
* `--hf-upload-type` - Repo type. Options: model, dataset (Default: model)

> [!WARNING]
> While training can be performed on a single NVIDIA GPU, it is very slow. It is strongly recommended
> to parallelize training across two or more GPUs using the --gpu option

#### Pipeline Breakdown

> [!TIP]
> The `genecad train` pipeline is modular and fully **resumable** - if the output from a given
> step is present in the output directory, the pipeline will skip that step.

0. Download data - Fetch training FASTA and GFF3 files from HuggingFace repositories
1. Link - Create symlinks to standardize naming conventions as expected by the software config
2. Extract GFF - Parse gene annotations into a flat feature table (Parquet)
3. Tokenize - Tokenize genome sequences into .zarr format
4. Filter - Remove incomplete or invalid gene features
5. Stack - Convert features into genomic interval windows
6. Label - Assign per-token class labels from the filtered intervals
7. Split - Sample training windows and split into train/validation sets
8. Train - Fine-tune GeneCAD with Pytorch DDP + Pytorch Lightning

#### Outputs

```
<OUTPUT_DIR>/
├── training.log                        ← full training log (tee'd to stdout)
├── checkpoints/
│   └── *.ckpt                          ← Lightning checkpoints
└── pipeline/                           ← intermediate files (can be large)
    ├── extract/
    │   ├── raw_features.parquet        ← parsed gene annotations
    │   └── tokens.zarr                 ← tokenized genome sequences
    ├── transform/
    │   ├── features.parquet            ← filtered features
    │   ├── intervals.parquet           ← stacked genomic intervals
    │   ├── labels.zarr                 ← per-token class labels
    │   ├── sequences.zarr              ← sequence + label dataset
    │   └── windows.zarr                ← sampled training windows
    └── prep/
        └── splits/
            ├── train.zarr              ← training split
            └── valid.zarr              ← validation split
```

> [!WARNING]
> The `pipeline/` directory can be **several hundred GB** depending on genome sizes and number of
> species. It is safe to delete after training — checkpoints are self-contained. The pipeline is
> resumable, so intermediate files are preserved by default to avoid recomputation.

### Predict

For most users, we recommend running the prediction pipeline using the end-to-end command line
interface `genecad predict` or the associated bash script `predict.sh`. Both methods use the same
set of options.

#### Command line usage

```bash
genecad predict [OPTIONS]
```

* `--input-fasta` `-i` - Fasta sequence to be annotated. Gzipped files are supported. Sequences without bases are skipped.
* `--output-dir` `-o` - Output directory
* `--species-name` `-s` - Name of species or sample. Output files use this as a prefix.
* `--mode` `-m` - Mode, or set of models to use. Options: plant, animal. (Default plant)
* `--top-n-contigs` `-n` - Predict only the `N` longest fasta sequences in the input. Must be an integer or "all". (Default: all)
* `--min-transcript-length` `-l` - Minimum allowed transcript length. Shorter transcripts will be removed. (Default: 3)
* `--cpu-workers` `-c` - CPU workers used during GFF export and hybrid decoding. (Default: 1)
* `--max-parallel-chromosomes` - How many chromosomes are decoded and exported to GFF at the same time. This is
not a number of CPUs. Frame-aware decoding needs about 0.35 GB of RAM per Mb of chromosome and plain or hybrid
decoding about 0.05 GB (the predictions are read segment by segment), so several large chromosomes at once can run
out of memory. `auto` uses these RAM estimates to choose concurrency, capped at the available CPU cores divided by
`--cpu-workers` (at least one chromosome, up to 16), independently of the GPU count. Genomes with thousands
of small scaffolds are no longer decoded one at a time. Set a number to override. Sequences shorter than 1 Mb are
decoded in groups, one process per step for each group, because starting a step takes longer than decoding a small
scaffold. If even one chromosome is estimated to exceed available RAM, the pipeline warns and runs one at a time;
this does not guarantee it will fit. (Default: auto)
* `--batch-size` `-b` - How many windows are read per step on each GPU (Default is auto-scaled to GPU VRAM, at most 35).
It does not change the predictions: the model always runs on groups of `--compute-batch-size` windows.
* `--compute-batch-size` - How many windows the model runs at once (Default: 8). Windows are grouped by their position
in the sequence, so the output does not depend on `--batch-size`, free VRAM, the number of GPUs or reruns. Needs about
10 GB of GPU memory. Changing it changes the predictions slightly, so keep the default to compare runs.
* `--content-windows` - Place the prediction windows by sequence content instead of counting them from the start of the
chromosome, so the same DNA gets the same annotation wherever it sits in the assembly. About 20% faster than the
default windows. `--content-min-gap` and `--content-max-gap` set the spacing of the window anchors (Default: 3072 and 6144).
* `--gpus` `-g` - Comma-separated GPU indexes, or "all" for all visible GPUs (Default: 0, the first GPU only).
Only one GPU is used unless you ask for more, so a run does not take GPUs that other jobs on a shared server are using.
To use every GPU on the machine, pass `--gpus all`; to pick some, pass their indexes, e.g. `--gpus 0,1`.
With several GPUs, chromosomes are split across them, or a single chromosome is split when there are more GPUs than
chromosomes. The predictions are the same as on one GPU.
When `CUDA_VISIBLE_DEVICES` is set by Slurm or a container, indexes refer to that list:
with `CUDA_VISIBLE_DEVICES=2,3`, `--gpus 0` uses physical GPU 2 and `--gpus all` uses
only GPUs 2 and 3. Prediction and protein refinement use the same selected devices.
A single-node Slurm batch job uses the same automatic GPU dispatch as local execution.
* `--launcher` - Custom entrypoint command to launch predict.py (e.g. a torchrun wrapper).
If set, overrides the automatic launcher. Can also be set via the LAUNCHER environment variable.
Multi-process launchers must supply `RANK`, `WORLD_SIZE`, `LOCAL_RANK` and the distributed
rendezvous configuration (`MASTER_ADDR`, `MASTER_PORT`), as torchrun does.
(Default: automatically selected Python or torchrun launcher)
* `--model-checkpoint` - Overrides the GeneCAD head model set by `--mode`. Accepts a local path to a `.ckpt` file or a
HuggingFace model repo ID. Note that this does **not** override the base PlantCAD model set by `--mode`
* `--decoder` - How per-base predictions become gene models: `hybrid`, `frame-aware` or `plain`. (Default: hybrid)
  * `hybrid` decodes each chromosome with the original 5-state Viterbi, then uses frame-aware decoding only around genes
  that need it (see [hybrid decoding](docs/hybrid_decode.md)): transcripts that ORF repair cannot fix are re-decoded
  locally, and consecutive same-strand genes that one frame-aware transcript spans are merged. Frame-aware decoding
  constrains the CDS to begin on ATG, end on a stop codon, stay in frame across introns and contain no in-frame stop.
  * `frame-aware` decodes whole chromosomes frame-aware (the v0.5.0 default). It also creates new loci made of tiny ORFs
  and splits long genes into several ORFs.
  * `plain` uses the 5-state Viterbi only, which ignores the genome sequence.
* `--no-frame-aware` - Deprecated, use `--decoder plain` instead.
* `--merge-max-gap` - Largest gap (bp) between consecutive same-strand genes for which hybrid decoding tries a merge.
(Default: 20000)
* `--keep-partial` - Keep transcripts that cannot be made a valid ORF (flagged `partial=true`) instead of dropping them.
* `--filter-unmerged` - Also remove gene models whose protein ReelProtein scores below 0.5. This raises precision,
lowers recall and removes some conserved (BUSCO) genes, and makes ProtT5 embed every protein. By default all gene
models are kept and ReelProtein only decides merges of adjacent fragments. See [refine](docs/refine.md).
* `--clean-intermediates` - Save disk space. The sequence and interval files of a chromosome are deleted once its
predictions are decoded, and the prediction files (the largest, about 50 MB per Mb of sequence) are deleted once the
final GFF is written. All GFF files are kept, so repeating the run afterwards does nothing. The prediction files are
needed again only if the hybrid GFF in `intermediate/` is deleted (deleting the final GFF only repeats the refinement);
they are then predicted again, which needs a GPU. They are needed throughout the run, so this lowers the disk use after
the run, not the peak.
* `--allow-missing-predictions` - Hybrid decoding needs the prediction files of every sequence. If they were deleted,
the sequence is predicted again by default. With this option it is not: its partial genes stay as they are and it
takes no part in merging.
* `--min-intron-length` - Shortest intron frame-aware decoding may emit. Guards against short introns being invented
to step over an in-frame stop codon. Lower it for compact genomes with genuinely short introns. (Default: 20)
* `--min-coding-run-length` - Runs of coding sequence adjacent to an intron shorter than this are penalized, not
forbidden (see `--exon-length-strictness`). Guards against an intron being invented immediately after the start codon
or immediately after another intron, without also destroying genuine short exons. Use 0 to disable the penalty
entirely. (Default: 9)
* `--exon-length-strictness` - How strongly to penalize a run of coding sequence below `--min-coding-run-length`. 0 removes the
penalty; larger values fall off more steeply and converge on treating `--min-coding-run-length` as a hard floor. Strong
per-base emission evidence can still outweigh the penalty at any setting above 0, which is what lets genuine short
boundary exons survive. (Default: 16)
* `--allow-u12-introns` - Also allow U12-type AT-AC introns during frame-aware decoding, in addition to the default
GT-AG/GC-AG. These are real but rare; enabling this roughly doubles the intron state count and slows decoding
accordingly.
* `--orf-max-shift` - Maximum distance (nt, in spliced transcript coordinates) that the start and stop codon may be
moved when repairing CDS boundaries against the genome sequence. Repairs never alter exon structure and never leave
the predicted exonic sequence; models that cannot be resolved this way are flagged `partial=true` rather than
forced, and are dropped unless `--keep-partial` is set. Use 0 to disable repair. (Default: 300)

#### Pipeline Breakdown

> [!TIP]
> The `genecad predict` pipeline is modular and fully **resumable** - if the output from a given
> step is present in the output directory, the pipeline will skip that step. The merged GFF is
> built again on every run and replaced only if it changed (for example after a chromosome was
> processed again), and the ORF repair, hybrid and refinement steps are then redone from it. A
> chromosome whose folder you delete is processed again. A finished step is also redone when an
> option it uses changed: each chromosome is decoded again after a change of `--mode`,
> `--min-transcript-length` or frame-aware decoding (`--decoder frame-aware` and its options), ORF
> repair after a change of `--orf-max-shift`, `--keep-partial` or `--decoder`, and hybrid decoding
> after a change of its options. Prediction files that fail verification, for example because
> some of them were deleted, are predicted again (on a GPU). An output directory holds the results
> of one FASTA file: for another genome, use another output directory.

The FASTA identity is kept in `.state/input_fasta.json`. Changing bases is detected even
when file size and modification time are preserved. An older output directory without
this identity cannot be verified safely; use a new output directory. Keep the `.state`
directory when moving results between servers. Automatic CPU parallelism uses remaining
cgroup memory (after current usage) and CPU quotas, including combined cgroup v1 mounts.
Existing ORF and hybrid outputs are rebuilt when their recorded validation revision is
older or unknown, so updating the validator also replaces previously accepted invalid CDS.

For manual cleanup, delete whole sequence or interval Zarr directories; deleting individual
files inside those stores is not automatically repaired. Prediction segments have separate
checksums and can be repaired selectively. Keep the original FASTA, `.state`, and GFF outputs,
and finish or stop the current run before removing intermediates. A missing intermediate is
regenerated only when a later step needs it. Resume supports a different batch size or GPU
count, but changing model weights, tokenizer, dtype, window settings, or PyTorch version can
invalidate prediction checkpoints. Use a new output directory when changing models; see
[prediction resume details](docs/predict.md#resuming-interrupted-predictions).

The individual components of the prediction pipeline are also accessible as python scripts.
While this is not the main recommended method to run the GeneCAD pipeline, some users may
find it useful to run individual steps for fine-grained control of parameters and/or
debugging purposes. Only some steps require a compatible GPU, so users with limited GPU access
may wish to run other steps on a CPU-only machine and transfer intermediate files as necessary.

Refer to the `docs/` folder for full parameter lists for each step/script.

![breakdown of prediction pipeline steps and outputs](docs/prediction_pipeline.svg)

1. [Prepare fasta](docs/extract_fasta.md) - `scripts/extract_fasta.py` - Converts fasta sequence to .zarr format for use in later steps
   1. (Optional) [Create manifest](docs/create_manifest.md) - `scripts/create_manifest.py` - Steps 2-5 process one chromosome/contig at a time.
   For convenience, this step creates a manifest file describing all the contigs in the input fasta, which can be passed in to each
   subsequent step to run all chromosomes sequentially.
2. [Predict bases](docs/predict.md) - `scripts/predict.py` - **REQUIRES GPU** - Uses the GeneCAD model to perform base-level prediction of genome annotations.
3. [Predict Genomic Intervals](docs/detect_intervals.md) - `scripts/detect_intervals.py` - Uses Viterbi decoding with fixed transitions to predict genomic
   intervals or regions from the base-level predictions.
4. [Export GFFs](docs/export_gff.md) - `scripts/export_gff.py` - Converts the genomic intervals to GFF format.
5. [Filter GFFs](docs/filter_raw_gff.md) - `scripts/filter_raw_gff.py` - Removes fragmented or excessively short gene models.
6. [Merge Chromosme GFFs](docs/merge_gff.md) - `scripts/merge_gff.py` - Merges per-chromosome GFF files into a single unified file.
7. [Repair ORFs](docs/fix_orf.md) - `scripts/fix_orf.py` - Repairs CDS boundaries against the genome sequence so each transcript is a valid, translatable ORF.
   1. [Hybrid decoding](docs/hybrid_decode.md) - `scripts/hybrid_decode.py` - With `--decoder hybrid` (the default), rescues transcripts
   ORF repair could not fix and merges split genes by frame-aware decoding of local windows.
8. [Refine with ReelProtein](docs/refine.md) - `scripts/refine.py` - Uses ReelProtein to decide merges of adjacent gene fragments and,
with `--filter-unmerged`, to remove gene models unlikely to encode a functional protein. Needs a GPU only when there are proteins to score.

#### Outputs

After running, the output directory contains:

```
<OUTPUT_DIR>/
├── <SPECIES_ID>_GeneCAD_final.gff    ← the final annotation: use this file
├── intermediate/                     ← for troubleshooting
│   ├── <SPECIES_ID>_GeneCAD_raw.gff        all chromosomes merged, before ORF repair
│   ├── <SPECIES_ID>_GeneCAD_orf.gff        after ORF repair (step 7)
│   ├── <SPECIES_ID>_GeneCAD_orf_report.tsv ORF repair result per transcript
│   └── <SPECIES_ID>_GeneCAD_hybrid.gff     after hybrid decoding (--decoder hybrid only)
└── <CHR_ID>/                         ← per-chromosome intermediates
    ├── predictions_<CHR_ID>/               the model's per-base predictions
    ├── sequences_<CHR_ID>.zarr
    ├── intervals_<CHR_ID>.zarr
    ├── predictions_raw_<CHR_ID>.gff
    └── predictions_filtered_<CHR_ID>.gff
```

| File | What it is | Use it? |
|---|---|---|
| `<SPECIES_ID>_GeneCAD_final.gff` | Final gene models. With the default settings every transcript has a complete ORF. | **Yes** |
| `intermediate/*_hybrid.gff` | Input to the last step (ReelProtein refinement) | No |
| `intermediate/*_orf.gff` | After ORF repair; may still contain `partial=true` transcripts | No |
| `intermediate/*_raw.gff` | Before ORF repair | No |

> [!TIP]
> GeneCAD intermediate files are typically several times larger than the input FASTA file
> and can easily be 10s-100s Gb in total. Use `--clean-intermediates` to delete the .zarr files
> as the run proceeds, or delete them yourself after checking the final GFF. Keep the
> `predictions_<CHR_ID>/` folders if you may want to re-run the CPU steps later (for example
> with another `--decoder`): with them, a re-run skips the GPU prediction. If they are gone or
> damaged and a step that needs them is run again, the chromosomes are predicted again (on a GPU).

### Evaluate

The evaluation pipeline runs a suite of evaluation tools to compare GeneCAD predictions to a
reference annotation. It is self-contained for Sections 1, 2, 3, and 5. Section 4 uses BUSCO
if you enable it, but BUSCO is optional. It can be run either using the `genecad evaluate`
command-line interface, or by running the python script `scripts/evaluate.py` directly.

> [!CAUTION]
> The evaluation script is designed to compare sorted protein-coding genes only.
> Filter any input GFF files for features other than protein-coding genes and their components
> before using this command.

#### Command Line Usage

```bash
genecad evaluate \
  --ref   /path/to/reference.gff3 \
  --pred  /path/to/Athaliana_GeneCAD_final.gff \
  --fasta /path/to/genome.fa \
  --output report.txt
```

* `--ref` - Reference annotations, in GFF3 format
* `--pred` - Predicted annotations, in GFF3 format (GeneCAD or other annotation tool)
* `--fasta` - Genome FASTA file (required for splice site analysis and BUSCO)
* `--lineage` - BUSCO lineage dataset (Default: embryophyta_odb10)
* `--cpu` - Number of CPUs to use for BUSCO (Default: 32)
* `--busco-out` - BUSCO output directory (Default: busco_eval/)
* `--busco-env` - conda/mamba environment name used for BUSCO auto-detection (Default: busco-5.5.0)
* `--busco-cmd` - Explicit BUSCO command prefix
* `--busco-activate-script` - Optional shell script to activate BUSCO environment
* `--skip-busco` - Skip the BUSCO section of the evaluation
* `--auto-install-busco` - If BUSCO software is missing, attempt to create environment `--busco-env` and install BUSCO there
* `--output` - Output report file (Default: stdout)
* `--fix-busco-env` - If BUSCO is broken, auto-repair the conda environment and retry

#### BUSCO Setup

In order to calculate BUSCO scores, the BUSCO software must be present in your environment. If BUSCO is already available
on your system, GeneCAD can pick it up automatically. If not, choose the option that matches your environment.

#### Specify BUSCO command directly

Use this option if BUSCO is not in your PATH, but is installed in an alternative location on your machine.

```bash
genecad evaluate \
  --busco-cmd /programs/busco-5.5.0/busco \
  --ref   /path/to/reference.gff3 \
  --pred  /path/to/Athaliana_GeneCAD_final.gff \
  --fasta /path/to/genome.fa \
  --output report.txt
```

#### Use a conda/mamba environment

Use this option if you have BUSCO installed in a dedicated conda or mamba environment.
Use `--auto-install-busco` to install BUSCO in the specified environment if it is not already installed.

```bash
genecad evaluate \
  --busco-env busco-5.5.0 \
  --ref   /path/to/reference.gff3 \
  --pred  /path/to/Athaliana_GeneCAD_final.gff \
  --fasta /path/to/genome.fa \
  --output report.txt
```

#### HPC with a site-wide activation script

Some HPCs may require a module activation to use certain software. If this is the case, activate
the module before running GeneCAD's evaluation pipeline, or specify the activation script.

```bash
genecad evaluate \
  --busco-activate-script /programs/miniconda3/bin/activate \
  --ref /path/to/reference.gff3 \
  --pred /path/to/prediction.gff3 \
  --fasta /path/to/genome.fa \
  --output report.txt
```
#### Skip BUSCO evaluation

Section 4 will not appear in the evaluation output

```bash
genecad evaluate \
  --skip-busco \
  --ref   /path/to/reference.gff3 \
  --pred  /path/to/Athaliana_GeneCAD_final.gff \
  --fasta /path/to/genome.fa \
  --output report.txt
```

> [!TIP]
> If you run BUSCO with `--augustus`, point `AUGUSTUS_CONFIG_PATH` to a writable directory:

```bash
mkdir -p "$HOME/augustus_config"
cp -r /programs/miniconda3/envs/busco-5.5.0/config "$HOME/augustus_config"
export AUGUSTUS_CONFIG_PATH="$HOME/augustus_config/config"
```

#### Outputs

<details><summary>Example output (*Arabidopsis thaliana*)</summary>

```
==============================================================
SECTION 1 – CDS-Based Evaluation (UTRs ignored)
  Gene is correct if its CDS chain matches ANY ref isoform.
==============================================================

  Reference : 26867 loci | 32588 transcripts | 145570 unique CDS exons
  Predicted : 25267 loci | 25267 transcripts | 137742 unique CDS exons

--- CDS-exon-level ---
  Precision : 0.9086   Recall : 0.8597   F1 : 0.8835

--- Locus-level ---
  Precision : 0.7571   Recall : 0.7120   F1 : 0.7338

--- Transcript-level ---
  Precision : 0.7571   Recall : 0.5870   F1 : 0.6613


==============================================================
SECTION 2 – Full Exon Evaluation (includes UTRs)
  Intron chain / Locus[IC]: multi-exon transcripts only.
==============================================================

--- Base level (nucleotides) ---
  Precision : 0.9907   Recall : 0.6801   F1 : 0.8065

--- Intron level (splice junctions) ---
  Precision : 0.9173   Recall : 0.7959   F1 : 0.8523

--- Intron chain level ---
  Precision : 0.6179   Recall : 0.3677   F1 : 0.4610


==============================================================
SECTION 3 – Splice Site Analysis
==============================================================

  Total introns analysed : 112475
  GT-AG (canonical)      : 110788  (98.50%)
  GC-AG (semi-canonical) :   1687  ( 1.50%)
  Other (non-canonical)  :      0  ( 0.00%)


==============================================================
SECTION 4 – BUSCO Evaluation
==============================================================

  C:99.1%[S:98.2%,D:0.9%],F:0.5%,M:0.4%,n:2326
  2306  Complete BUSCOs (C)
    12  Fragmented BUSCOs (F)
     8  Missing BUSCOs (M)


==============================================================
SECTION 5 – Site-Level Error Breakdown
  TIS = Translation Initiation Site
  TTS = Translation Termination Site
==============================================================

  Site             Ref    Pred      TP     FP     FN    Prec     Rec      F1
  TIS            28301   25267   23006   2261   5295  0.9105  0.8129  0.8589
  TTS            28340   25267   22998   2269   5342  0.9102  0.8115  0.8580
  Junc.Donor    125574  112475  106403   6072  19171  0.9460  0.8473  0.8940
  Junc.Acc.     126788  112475  106654   5821  20134  0.9482  0.8412  0.8915
```
</details>

**Section 1 - CDS-based Evaluation (UTRs ignored)**

Evaluates if the CDS chain matches ANY reference isoform.

1. CDS-exon-level - Boundaries of coding exons match exactly
2. Locus-Level - Gene correct if any isoform's CDS chain matches a reference isoform
3. Transcript-level - Exact full-isoform CDS chains match

**Section 2 - Full Exon Evaluation (includes UTRs)**

1. Base - Nucleotide-level overlap of predicted vs. reference exons
2. Intron - Exact splice junction donor/acceptor pair match
3. Intron chain - All splice junctions in a transcript match - This is
equivalent to the full transcript matching with the exception that the transcription
start and stop sites can differ

**Section 3 - Splice Site Analysis**

1. Counts total introns, canonical splice motifs, and non-canonical splice motifs

**Section 4 - BUSCO Evaluation**

1. BUSCO complete/fragmented/missing counts

**Section 5 - Site-level Error Breakdown**

1. TIS/TTS - Translation Initiation (start) and Termination (stop) site prediction accuracy
2. Donor/Acceptor - Donor splice site and Acceptor splice site prediction accuracy

### Summarize

This command summarizes training data, inspecting class balances, masking rates, and terminal codon frequencies of
the training and validation splits. This utility provides key statistics to ensure your model gradients remain
stable across custom datasets and species variations. It can be run using the command line interface
`genecad summarize` or by running the python script `scripts/summarize.py` directly.

#### Command Line Usage

```bash
genecad summarize summarize_training_dataset \
  --input genecad_result/training/plant/pipeline/prep/splits/train.zarr
```

* `--input` - Path to the input training dataset. This is a .zarr file
generated by `scripts/sample.py generate_training_splits`, Step 7 of the pipeline.
It is usually called `train.zarr` or `valid.zarr`
* `--limit` - Limits the number of samples to summarize for debugging purposes

---

### Masked Motif Logistic Regression

Masked Motif Logistic Regression (MMLR) is used to evaluate gene models and choose training genomes
with high-confidence annotations. It calculates zero-shot PlantCAD masked motif scores for
four major features: start codon, stop codon, and donor and acceptor dinucleotides, if present. Then,
a simple logistic regression model fit to maize classical genes using a positive-unlabeled learning method
predicts whether each transcript is likely to be a functional protein-coding gene.

Use this pipeline to exclude low-confidence gene models from training or to evaluate gene
models produced by annotation pipelines.

For detailed information and usage instructions, see the [MMLR Documentation Page](docs/masked_motif_logistic_regression.md)

## Troubleshooting

Please refer to the [Troubleshooting Page](docs/troubleshooting.md) for a list of common
problems and their solutions, or check our [Issues](https://github.com/plantcad/genecad/issues) tab.

---

## Citation

If you use GeneCAD in your research, please cite:

```bibtex
@article{liu2025genecad,
  title   = {GeneCAD: Plant Genome Annotation with a DNA Foundation Model},
  author  = {Liu, Zong-Yan and Berthel, Ana and Czech, Eric and Stitzer, Michelle
             and Hsu, Sheng-Kai and Pennell, Matt and Buckler, Edward S. and Zhai, Jingjing},
  journal = {bioRxiv},
  year    = {2025},
  doi     = {10.1101/2025.10.31.685877},
  url     = {https://doi.org/10.1101/2025.10.31.685877}
}
```

---

## Development

<details><summary>Docker Build</summary>

```bash
# Build the image locally (requires Linux with Docker and NVIDIA drivers)
sudo usermod -aG docker ubuntu && newgrp docker
docker build --progress=plain --no-cache -t genecad:dev .

# Test the build — runs the full pipeline on the Arabidopsis example
docker run --rm --gpus all -v $(pwd):/workspace -w /workspace genecad:dev \
  bash /build/predict.sh
```

Official images are built and published automatically by
[`docker-publish.yml`](.github/workflows/docker-publish.yml) whenever
`Dockerfile`, `pyproject.toml`, `uv.lock`, `src/`, or `scripts/` change on
`main`, and on every version tag, as `ghcr.io/plantcad/genecad_v1:latest`
and `:<version>`. Each tag includes native `linux/amd64` and `linux/arm64`
images after both builds pass. There's no need to publish release images by hand.

</details>

### Reproduction

To reproduce the published GeneCAD results for *Juglans regia* (Walnut) chromosome 1:

<details><summary>Reproduce Results</summary>

```bash
mkdir -p data results

# Download FASTA and reference GFF from Hugging Face
huggingface-cli download plantcad/genecad-dev \
  data/plant/fasta/evaluation/Juglans_regia_chr1.fa.gz \
  --repo-type dataset --local-dir .
huggingface-cli download plantcad/genecad-dev \
  data/plant/gff/evaluation/Juglans_regia_chr1.gff3 \
  --repo-type dataset --local-dir .

# Run the full GeneCAD pipeline
docker run --rm --gpus all \
  -v $(pwd):/workspace -w /workspace \
  ghcr.io/plantcad/genecad_v1:latest \
  bash /build/predict.sh \
    -i data/plant/fasta/evaluation/Juglans_regia_chr1.fa.gz \
    -o results \
    -s Jregia \
    -m plant

# Evaluate against the reference annotation
docker run --rm \
  -v $(pwd):/workspace -w /workspace \
  ghcr.io/plantcad/genecad_v1:latest \
  genecad evaluate \
    --ref   data/plant/gff/evaluation/Juglans_regia_chr1.gff3 \
    --pred  results/Jregia_GeneCAD_final.gff \
    --fasta data/plant/fasta/evaluation/Juglans_regia_chr1.fa.gz \
    --output results/Jregia_eval_report.txt
cat results/Jregia_eval_report.txt
```

Expected results (Section 1 CDS-based, Locus-level):

```
--- Locus-level ---
  Precision : 0.7571
  Recall    : 0.7120
  F1        : 0.7338
```

</details>

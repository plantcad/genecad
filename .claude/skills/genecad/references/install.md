# Installing GeneCAD

Authoritative sources: README "Quick Start", `docs/alternative_installation_methods.md`, `docs/tacc_vista.md`.

## Contents
- Choosing a method
- uv install (x86-64 and GH200/ARM64)
- Containers (Docker, Apptainer/Singularity)
- SLURM notes
- Cloud GPU with SkyPilot
- Verifying the install

## Choosing a method

| Situation | Method |
|---|---|
| Linux workstation/server with GPU, matching CUDA | uv install (recommended) |
| flash-attn / mamba-ssm / causal-conv1d won't build, or CUDA/GCC are mismatched | Container (everything is pre-built) |
| HPC without Docker | Apptainer/Singularity pulling the same image |
| GH200 / ARM64 (e.g. TACC Vista) | uv install via the same script (it dispatches to the ARM64 installer), or the multi-platform container |
| No GPU anywhere | Cloud GPU via SkyPilot, or an HPC allocation |
| Mac | Not supported for inference |

The container route is the fastest fix for almost every build failure, so offer it early rather than debugging compiler versions at length.

## uv install

Requires Python 3.12 (uv manages it), CUDA >= 12.4, ~20 GB free disk.

```bash
git clone https://github.com/plantcad/genecad.git
cd genecad
uv venv
source .venv/bin/activate
bash scripts/install_release.sh
```

Notes:
- `mamba-ssm` and `causal-conv1d` compile from source; expect 3-30 minutes. This must happen on a node where the GPU is visible so the correct PyTorch/CUDA build is chosen.
- `GENECAD_VERSION` and `PYTORCH_CUDA_INDEX` env vars override the release version and PyTorch index.
- The script ends with an editable install of the checked-out repo, so keep the checkout where it is.
- `genecad` must be run with the venv activated (`source .venv/bin/activate` in every new shell and in SLURM scripts).

### GH200 / ARM64

On ARM64 the same `bash scripts/install_release.sh` hands off to `scripts/install_arm64.sh`. x86 CUDA wheels cannot be reused.

```bash
module load gcc/14.2.0 cuda/12.8     # TACC Vista; names differ elsewhere
bash scripts/install_release.sh
python scripts/check_install.py      # on a GPU node
```

- Needs `nvcc` (CUDA toolkit) and a compatible C++ compiler for the source builds; allow >= 30 GB free and a ~2 hour allocation for the first build. Built wheels are cached (under `$WORK/.cache/genecad/arm64-cu128-cp312`, or `~/.cache/...`) so later installs are fast.
- On a CPU-only build node add `--skip-gpu-check`, then validate on a GPU node.
- Do **not** run `uv sync` afterwards: the lock file's Triton entry is x86-only.
- Flags: `--wheel-dir PATH`, `--venv PATH`, `--jobs N`.

## Containers

Image: `ghcr.io/plantcad/genecad_v1:latest` (multi-platform: linux/amd64 and linux/arm64). Tags published before ARM64 support are x86-only; check with `docker manifest inspect`. The repo is mounted at run time, so clone it for `predict.sh`.

```bash
git clone https://github.com/plantcad/genecad && cd genecad
docker pull ghcr.io/plantcad/genecad_v1:latest
docker run --rm --gpus all -v $(pwd):/workspace -w /workspace \
  ghcr.io/plantcad/genecad_v1:latest \
  bash predict.sh -i /workspace/data/my_plant.fa -o /workspace/output -s Zmays -m plant
```

Apptainer / Singularity (needs `--nv` for GPUs; a SIF is architecture-specific, so build it on the target architecture):

```bash
apptainer pull genecad.sif docker://ghcr.io/plantcad/genecad_v1:latest
apptainer exec --nv --bind "$PWD:/workspace" --pwd /workspace genecad.sif \
  /usr/local/bin/genecad bash predict.sh -i /workspace/genome.fa -o /workspace/output -s MySpecies -m plant
```

Container gotchas: the FASTA must live under the bind-mounted directory; use the container-side path (`/workspace/...`) in `-i`/`-o`; if the site aliases Docker (e.g. `docker1`), substitute it; on TACC Vista run `module load tacc-apptainer`.

## SLURM

- Install and run on a GPU node. `salloc --gres=gpu:1 ...` then `srun --pty bash -i` gives a shell that can see the GPU.
- Activate the venv inside the batch script.
- Multi-GPU, single node: request `--gres=gpu:4` and pass `--gpus all`. Chromosomes are spread over GPUs; if there are fewer chromosomes than GPUs, the longest are split across them. When Slurm sets `CUDA_VISIBLE_DEVICES`, `--gpus` indexes refer to that visible list.
- Multi-node: `#SBATCH --nodes=N` and launch with `srun`; GeneCAD detects the topology and bypasses its local launcher. If the cluster needs a custom entrypoint use `--launcher` or the `LAUNCHER` env var (it must supply `RANK`, `WORLD_SIZE`, `LOCAL_RANK`, `MASTER_ADDR`, `MASTER_PORT`).
- Compute nodes often have no internet: pre-download model weights on the login node.

Minimal batch script:

```bash
#!/bin/bash
#SBATCH --nodes=1 --gres=gpu:1 --time=12:00:00
source /path/to/genecad/.venv/bin/activate
genecad predict -i /abs/genome.fa -o /abs/out -s MySpecies -m plant --cpu-workers 8
```

Adjust partition, account, time and module loads to the site; ask the user for these rather than inventing them.

## Cloud GPU (SkyPilot)

Run from the user's laptop or an HPC login node, not a compute node. Install SkyPilot in its **own** virtualenv (it conflicts with GeneCAD's dependencies).

```bash
python3 -m venv ~/skypilot-env && source ~/skypilot-env/bin/activate
pip install "skypilot[lambda]>=0.10.3"
sky api start && sky check lambda
sky launch --num-nodes 1 --yes --no-setup --cluster genecad examples/configs/cluster.sky.yaml
sky exec genecad 'docker pull ghcr.io/plantcad/genecad_v1:latest && docker run --rm --gpus all -v $(pwd):/workspace -w /workspace ghcr.io/plantcad/genecad_v1:latest bash predict.sh -i my_genome.fa -s MySpecies'
rsync -avz genecad:~/sky_workdir/genecad_result/ ./genecad_result/
sky down genecad --yes     # stops billing: always remind the user
```

- Put a custom FASTA at the repo root (e.g. `genecad/my_genome.fa`), not under `data/`: SkyPilot honours `.gitignore`, which excludes `data/`.
- Provider API keys (e.g. Lambda's `~/.lambda_cloud/lambda_keys`) are entered by the user, not by you.
- Cloud nodes bill until `sky down`. Say so when starting one.

## Verifying the install

```bash
genecad --help
python -c "import torch; print(torch.version.cuda, torch.cuda.is_available())"   # need a CUDA version and True
python scripts/check_install.py      # validates native CUDA kernels; on a GPU node
genecad predict                       # Arabidopsis smoke test: downloads data, ~2 GPU-hours on an A100
```

The Arabidopsis test is a real full run, not a quick ping. If the user only wants to confirm the install, `check_install.py` plus a successful model load is enough; offer the full test when they want an end-to-end check.

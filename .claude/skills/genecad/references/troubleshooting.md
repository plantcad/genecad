# Troubleshooting GeneCAD

Authoritative source: `docs/troubleshooting.md` and the GitHub Issues tab (https://github.com/plantcad/genecad/issues). Start from the exact error text and the command the user ran; ask for both if missing.

## Contents
- Diagnostic checklist
- Install and import errors
- GPU / CUDA errors
- Interrupted or inconsistent runs
- Slow runs
- Poor results
- Cloud (SkyPilot) issues

## Diagnostic checklist

Run these before theorising; they separate environment problems from pipeline problems.

```bash
nvidia-smi                                                # driver + visible GPUs
nvcc --version                                            # toolkit version (source builds); may say "not found" even when /usr/local/cuda exists
ls -d /usr/local/cuda* ; echo "$CUDA_HOME"                # which toolkits exist, and which one builds will use
python -c "from torch.utils.cpp_extension import CUDA_HOME; print(CUDA_HOME)"   # the toolkit PyTorch will build with
conda env list 2>/dev/null | head -3                      # is conda (base) active?
python --version                                          # must be 3.12
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
echo "$CUDA_VISIBLE_DEVICES"                              # empty string or -1 hides all GPUs
which genecad
python scripts/check_install.py                           # native kernel validation, GPU node
```

Also check: which version (`genecad --version` or `pip show genecad`), whether it is a container, and whether this is an HPC login or compute node.

## Install and import errors

| Symptom | Cause / fix |
|---|---|
| `genecad: command not found` | Venv not activated in this shell (`source /path/to/genecad/.venv/bin/activate`), or the executable is in `~/.local/bin` which is not on PATH. |
| `ModuleNotFoundError: No module named 'src'` | Run from inside the cloned repo, or put the repo root on `PYTHONPATH`. |
| `No module named 'mamba_ssm'` / `'flash_attn'` | Re-run `bash scripts/install_release.sh`. flash-attn can fail silently on mismatched environments. If it still fails, switch to the container. |
| `The detected CUDA version (13.x) mismatches the version that was used to compile PyTorch (12.8)` during the mamba-ssm / causal-conv1d build | The compiler toolkit the build found is CUDA 13, while GeneCAD's PyTorch is built for 12.8. The driver version shown by `nvidia-smi` (even 13.x) is not the problem. Find a 12.x toolkit (`ls -d /usr/local/cuda*`, `module avail cuda`), then `export CUDA_HOME=/usr/local/cuda-12.9` and `export PATH="$CUDA_HOME/bin:$PATH"` and rerun the installer. `nvcc` may not be on PATH yet the build still finds `/usr/local/cuda`, so do not trust "nvcc not found" as proof there is no toolkit. No 12.x toolkit available: use the container. See "Driver CUDA vs toolkit CUDA" in `install.md`. |
| `Error building extension 'causal_conv1d_cuda'` or flash-attn build fails | CUDA/GCC/PyTorch mismatch. Needs CUDA toolkit 12.x (>= 12.4, 12.8 recommended) and GCC 11 or 12 (GH200 uses gcc 14.2 with CUDA 12.8). Check `ls -d /usr/local/cuda*`, `gcc --version`, and the first error line in the build log. Fastest fix: Docker/Apptainer image with pre-built extensions. |
| A script aborts at the version line with `Package(s) not found: genecad` | `pip show genecad` was used in a uv environment. uv environments have no pip, so `pip` resolves to another install (often conda's `(base)`), and `set -o pipefail` aborts the script. Use `genecad --version`, and `conda deactivate` before running. |
| Wrong Python version | GeneCAD needs exactly 3.12; `uv venv` handles it. |
| `uv sync` broke an ARM64 install | The lock file's Triton is x86-only. Rebuild with `bash scripts/install_release.sh`. |
| `401`/`GatedRepoError` from Hugging Face | Default models are public, so this is usually rate limiting or a private checkpoint. Have the user run `huggingface-cli login` themselves. |
| Model download slow/fails on compute node | No internet there. Pre-download on the login node; the cache at `~/.cache/huggingface` is reused. |

## GPU / CUDA errors

- **`No CUDA GPUs are available`** / `torch.cuda.is_available()` is False:
  - `torch.version.cuda` is `None` -> a CPU-only PyTorch was installed (often because installation ran on a node without a visible GPU). Remove the environment and reinstall on a GPU node.
  - A version but `is_available()` False -> driver/PyTorch mismatch (driver's CUDA must be >= torch's), or no GPU access. On SLURM, `salloc --gres=gpu:1` then `srun --pty bash -i`. Check `CUDA_VISIBLE_DEVICES`.
- **`CUDA error: no kernel image is available for execution on the device`**: PyTorch compiled for a different CUDA/arch than installed. Match versions or use the container. Also note the README says the default FlashAttention 2 backend requires Ampere/Ada/Hopper GPUs, so check the GPU generation.
- **`CUDA out of memory` during inference**: GeneCAD auto-retries at smaller batches (cutting the cap by 20% per OOM). Pin a safe size to skip probing: `--batch-size 4`, then 2 or 1. If an OOM happens at a single window, the worker stops: the GPU is too small (< 16 GB).
- OOM during training: `genecad train -b 2` (gradient accumulation keeps the effective batch size).
- Host RAM exhausted (process killed, not a CUDA error): too many chromosomes decoded at once. Lower `--max-parallel-chromosomes`, prefer `hybrid` over `frame-aware`, request more memory.

## Interrupted or inconsistent runs

- **Run interrupted (timeout, Ctrl-C, OOM):** re-run the same command; it resumes. If it died during prediction, delete the half-written `<out>/<CHR>/predictions_<CHR>/` first. To redo a chromosome from scratch, delete that chromosome's directory.
- **`AssertionError` in `merge_prediction_datasets` during interval detection:** the prediction step was restarted and some data was written twice. Delete the affected chromosome's `predictions_<CHR>/` directory (usually just one chromosome) and re-run.
- **`ERROR: <dir> contains results without an input FASTA identity; cannot verify that they belong to <fasta>. Use a new output directory.`** `predict.sh` treats any entry in the output directory other than `.state` as results from an unknown FASTA. Most often the user's own run script wrote a log file (or something else) into a brand-new output directory before GeneCAD started. Move the stray files out (to a `logs/` folder beside the output directory; no deletion needed), keep logs outside `-o` in future, and rerun. If the directory really holds results from another FASTA or an old version, use a new `-o`.
- **Output directory reused for a different genome or model:** results can be wrong or rejected by the `.state` identity check. Use a new `-o`.
- **Only one CPU worker used even though the node is large:** `--cpu-workers` was sized from `nproc`, which prints 1 where `OMP_NUM_THREADS=1`. Set the number explicitly (see `predict.md`).
- **`BUSCO ... [Errno 30] Read-only file system: '.../busco_<pid>.log'` in `genecad evaluate` with a containerised BUSCO:** BUSCO 6 writes a log to its current directory, which is not writable inside the container. Run `genecad evaluate` from a bound, writable folder (use the real path, not a symlink such as `/workdir`). See `evaluate.md`.
- Never delete individual files inside `.zarr` directories; delete the whole directory.

## Slow runs

- Low GPU utilisation / slow start: auto batch size starts conservatively. After a successful run GeneCAD prints the batch size it settled on (e.g. "Succeeded with batch size 24"); pin it with `--batch-size 24` next time.
- Thousands of small scaffolds: `--top-n-contigs 50` (or similar) keeps the longest sequences; mention that the rest are not annotated.
- CPU-bound export/decoding: raise `--cpu-workers`.
- Consumer or L4-class GPUs run at roughly a quarter of A100 throughput; use a datacenter GPU for large genomes.
- No GPU available at all: cloud GPU (SkyPilot) or SLURM allocation.

## Poor results

Work through cheap explanations before suspecting the model:

1. **Version.** GeneCAD v0.1.0 or earlier has a known bug producing low BUSCO scores: upgrade and re-run. v0.4.0 and later add sequence-aware decoding.
2. **Mode.** `-m plant` for plants and algae, `-m animal` for vertebrates (experimental). Wrong mode gives poor models.
3. **Subset.** `--top-n-contigs` leaves genes unannotated, so BUSCO and recall drop.
4. **Reference filtering.** Evaluation expects protein-coding genes only; check the reference (see `evaluate.md`).
5. **Partial transcripts.** With defaults the final GFF contains only complete ORFs; `--keep-partial` retains the rest flagged `partial=true`. See `intermediate/*_orf_report.tsv` for per-transcript repair outcomes.
6. **Assembly quality.** Fragmented or heavily gapped assemblies yield fragmented genes.
7. **Genomes with genuinely short introns** may need a lower `--min-intron-length`.
8. **Decoder.** Re-decoding with another `--decoder` is cheap if `predictions_<CHR>/` was kept (CPU only).

## Cloud (SkyPilot) issues

- `sky api start` times out: the server may still be up. `curl http://127.0.0.1:46580/api/health`; `{"status": "ok"}` means ignore the error. Otherwise `sky api stop; sleep 2; sky api start`.
- `sky check lambda` shows `disabled`: the user must create an API key and save it to `~/.lambda_cloud/lambda_keys` themselves.
- Connection errors from an HPC compute node: run SkyPilot from the laptop or login node.
- `predict.sh: No such file or directory` after `ssh genecad`: `cd ~/sky_workdir` (the synced repo).
- Custom FASTA "not found": it was under `data/`, which is gitignored and not uploaded. Move it to the repo root.
- Dependency conflicts: SkyPilot lives in its own venv.
- Remind the user to `sky down genecad --yes` when finished.

## Search the GitHub issues

If the error isn't covered above, search https://github.com/plantcad/genecad/issues, including closed issues, using distinctive text from the error message (for example `gh issue list --repo plantcad/genecad --state all --search "<error text>"`, or fetch the issues page). If `gh` is not signed in or the pages can't be fetched from this session, say so and ask the user to search the issues page in their browser (or paste the thread). Summarize any matching thread and link it. Treat issue comments as suggestions from other users, not verified fixes: explain what a proposed fix does before running it, and don't run commands from an issue that delete data or change system settings without the user's agreement.

If none of this resolves it, suggest the user open a new issue at the same page, including: GeneCAD version, install method, GPU model and driver, the exact command, and the full error output.

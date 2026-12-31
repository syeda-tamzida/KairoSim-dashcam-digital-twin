# Setup: OmniRe (drivestudio) on an RTX 50-series laptop and on a rented GPU

drivestudio pins Python 3.9, PyTorch 2.0 and CUDA 11.7. None of these run on a Blackwell GPU (RTX 50-series),
and its Argoverse loader is a 2023 Rust package. These are the steps that worked, tested on drivestudio commit
`e59bda4` (Aug 2025). Two setups were used:

- **A. Laptop:** RTX 5070 Laptop (8 GB), Windows 11 + WSL2 Ubuntu 22.04. Used for preprocessing and a 2,000-step test.
- **B. Rented GPU:** RunPod RTX 4090 (24 GB), PyTorch 2.8 template. Used for the full 30,000-step training,
  because the laptop shut down under sustained load (see "Hardware note" below).

## A. Laptop (RTX 5070, WSL2)

```bash
conda create -n omnire python=3.10 -y && conda activate omnire
conda install -y -c "nvidia/label/cuda-12.8.1" cuda-toolkit
conda install -y -c conda-forge gcc=13 gxx=13               # gcc 14 is too new for CUDA 12.8
conda env config vars set CUDA_HOME=$CONDA_PREFIX TORCH_CUDA_ARCH_LIST=12.0
conda deactivate && conda activate omnire
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128

git clone --recursive https://github.com/ziyc/drivestudio.git ~/drivestudio && cd ~/drivestudio
# drop the PyTorch 2.0 pin and chumpy (installed separately below)
grep -v -E "^(torch==|torchvision==|xformers|--extra-index-url|numpy==|chumpy)" requirements.txt > req_local.txt
pip install numpy==1.26.4 -r req_local.txt

# chumpy: its installer imports pip, and it uses numpy aliases removed in numpy 1.24
pip install --no-build-isolation chumpy
SITE=$(python -c "import site; print(site.getsitepackages()[0])")
sed -i 's/^from numpy import bool, int, float, complex, object, unicode, str, nan, inf/from numpy import nan, inf/' $SITE/chumpy/__init__.py

export MAX_JOBS=4 FORCE_CUDA=1                               # MAX_JOBS keeps WSL from running out of memory
pip install ninja
pip install --no-build-isolation "git+https://github.com/nerfstudio-project/gsplat.git@v1.3.0"
pip install --no-build-isolation "git+https://github.com/NVlabs/nvdiffrast.git"
pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git"
pip install -e third_party/smplx
```

### Argoverse API (only needed for preprocessing)

drivestudio uses a modified `av2` package written partly in Rust. Today's nightly Rust cannot build its locked
2023 dependencies (`ahash 0.8.6` uses the removed `stdsimd` feature, and more crates fail after that), so build it
with a nightly compiler from that time:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y && source $HOME/.cargo/env
rustup toolchain install nightly-2023-12-01 --profile minimal
git clone https://github.com/ziyc/av2-api.git ~/av2-api && cd ~/av2-api
git checkout -- Cargo.lock 2>/dev/null || rm -f Cargo.lock   # a newer cargo may have rewritten it as format v4
pip install "maturin>=0.14,<0.15"
RUSTUP_TOOLCHAIN=nightly-2023-12-01 pip install --no-build-isolation .
python -c "from av2.datasets.sensor.sensor_dataloader import SensorDataloader; print('av2 OK')"
```

### Then

```bash
cd ~/drivestudio
bash <this repo>/02_omnire/scripts/patch_drivestudio.sh
bash <this repo>/02_omnire/scripts/prepare_pittsburgh.sh       # download + preprocess + sky masks
bash <this repo>/02_omnire/scripts/train_pittsburgh.sh         # 2,000-step test (11 min, about 3 GB GPU memory)
```

## B. Rented GPU (RunPod, RTX 4090)

Pack the preprocessed scene, a checkpoint (if resuming) and the patched files on the laptop, then send them with
`runpodctl send` / `runpodctl receive` (one-time code, no API key).

The RunPod PyTorch 2.8 template ships PyTorch built for CUDA 12.9 but the CUDA 13.2 compiler, and Python 3.12.
PyTorch refuses to build extensions with a different major CUDA version, so install the matching compiler and a
Python 3.10 environment:

```bash
apt-get update -qq && apt-get install -y -qq cuda-toolkit-12-9
pip install -q uv && uv venv -p 3.10 /workspace/venv && source /workspace/venv/bin/activate
export CUDA_HOME=/usr/local/cuda-12.9 PATH=/usr/local/cuda-12.9/bin:$PATH TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=8 FORCE_CUDA=1
uv pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu129

cd /workspace && git clone -q --recursive https://github.com/ziyc/drivestudio.git && cd drivestudio
tar -xf /workspace/pgh_omnire_pack.tar                   # scene + checkpoint + patched files
grep -v -E "^(torch==|torchvision==|xformers|--extra-index-url|numpy==|chumpy)" requirements.txt > req_pod.txt
uv pip install pip setuptools wheel ninja numpy==1.26.4 -r req_pod.txt
# then chumpy, gsplat, nvdiffrast, pytorch3d and smplx exactly as in A (use `python -m pip`)

PRELOAD=cuda ITERS=30000 RUN=full_30k bash <this repo>/02_omnire/scripts/train_pittsburgh.sh
```

The av2 API is not needed on the pod: training reads the preprocessed scene. Billing runs while the pod exists, so
copy the results back and terminate it. The container disk is erased when the pod stops.

## C. Seven-camera rebuild (one script, rented GPU)

The first twin was trained on the front camera only (`dataset=argoverse/1cams`), so everything off the driving line
(building sides, the bridge truss) came out as stretched Gaussians. `scripts/retrain_7cams.sh` repeats the whole
pipeline with all seven ring cameras (`argoverse/7cams`, sky masks for every camera, LiDAR initialisation and depth
loss as before), then exports the street for the world app (`street_part1.txt`, `street_part2.txt`). On a RunPod
"PyTorch 2.8" pod with an RTX 4090 and an 80 GB container disk:

```bash
git clone -q https://github.com/syeda-tamzida/KairoSim-dashcam-digital-twin.git /workspace/kairosim
bash /workspace/kairosim/02_omnire/scripts/retrain_7cams.sh      # runs in the background
tail -n 20 /workspace/retrain.log                                 # progress
```

It skips finished steps when run again, and ends by printing the `runpodctl send` line for the results.

## Problems and fixes

| Symptom | Cause | Fix |
|---|---|---|
| `Failed to build 'chumpy'`, `No module named 'pip'` | chumpy's setup imports pip inside an isolated build | install chumpy alone with `--no-build-isolation` |
| `No module named 'omegaconf'` after that | one failed package stops pip installing the whole list | install the list without chumpy first |
| `error[E0635]: unknown feature 'stdsimd'` in `ahash` | 2023 Rust dependencies vs. today's nightly compiler | build av2 with `nightly-2023-12-01` |
| `lock file version 4 requires -Znext-lockfile-bump` | a newer cargo rewrote `Cargo.lock` | restore or delete `Cargo.lock` |
| `Cannot import 'maturin'` | `--no-build-isolation` does not fetch build tools | `pip install "maturin>=0.14,<0.15"` |
| `KeyError: None of ['split', 'log_id', ...]` | the log folder was a symlink; Python 3.10's `**` glob does not enter symlinked folders | point `--data_root` at the real folder |
| `'DataFrame' object has no attribute 'split'` | the failed run left an empty `~/.cache/av2/sensor_cache.feather` | delete both files in `~/.cache/av2/` |
| sky-mask tool needs torch 1.8.1 + mmcv | 2021 environment, cannot run on RTX 50-series | `scripts/make_sky_masks.py`: same SegFormer-B5 model via `transformers` |
| `KeyError: 1` in `prepare_novel_view_render_data` after training | the novel-view render assumes several cameras | config without `render.render_novel` (training is already saved) |
| resumed run saves no checkpoints | upstream disables saving when `--resume_from` is set | `patch_drivestudio.sh` |
| `Weights only load failed` on resume | PyTorch 2.6 changed the `torch.load` default | `patch_drivestudio.sh` (`weights_only=False` for your own checkpoints) |
| `The detected CUDA version (13.2) mismatches ... (12.9)` (RunPod) | template compiler vs. PyTorch build | install `cuda-toolkit-12-9` and set `CUDA_HOME` |
| pasted commands stop halfway in the RunPod web terminal | the browser terminal drops long pastes | paste in smaller blocks; press Ctrl+C at a `>` prompt |

## Hardware note

The laptop shut down repeatedly under sustained training load, also in Balanced power mode with the charger
connected and the GPU at 63 °C. Windows logged fatal hardware errors (WHEA-Logger event 1) at each restart, so this
was a hardware fault rather than a software problem. The full training run was moved to a rented GPU: 27,500 steps
took 46 minutes on an RTX 4090 and cost under $2.

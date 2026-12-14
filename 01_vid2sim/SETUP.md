# Setup: Vid2Sim on an RTX 5070 laptop (Windows + WSL2)

Tested on: RTX 5070 Laptop GPU (8 GB, Blackwell / sm_120), driver 592.27, 32 GB RAM, Windows 11 + WSL2 Ubuntu 22.04,
PyTorch 2.11.0+cu128, CUDA toolkit 12.8, Python 3.10.

The main difficulty is the new GPU generation: Vid2Sim pins PyTorch 2.1.1, which cannot run on sm_120,
and several CUDA extensions need small patches to compile. Every fix below was needed on this machine.

## 1. WSL2 and memory

```powershell
wsl --install -d Ubuntu-22.04
```

Inside Ubuntu, `nvidia-smi` must show the GPU (the Windows driver is used; install no driver in Linux).
Give WSL more memory: create `C:\Users\<you>\.wslconfig` (no `.txt` extension) with

```text
[wsl2]
memory=24GB
swap=16GB
```

then `wsl.exe --shutdown` and reopen Ubuntu.

## 2. Python, PyTorch, CUDA compiler

```bash
sudo apt install -y build-essential git wget ffmpeg cmake ninja-build imagemagick libgl1 libglib2.0-0
# Miniconda, then:
conda create -n vid2sim python=3.10 -y && conda activate vid2sim
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
conda install -y -c "nvidia/label/cuda-12.8.1" cuda-toolkit
conda install -y -c conda-forge "gcc_linux-64=13" "gxx_linux-64=13"   # CUDA 12.8 rejects gcc 14
conda env config vars set CUDA_HOME=$CONDA_PREFIX TORCH_CUDA_ARCH_LIST="12.0"
# stop other packages from replacing PyTorch or transformers
printf "torch==2.11.0+cu128\ntorchvision==0.26.0+cu128\ntorchaudio==2.11.0+cu128\ntransformers==4.46.3\n" > ~/constraints.txt
conda env config vars set PIP_CONSTRAINT=$HOME/constraints.txt
conda deactivate && conda activate vid2sim
```

## 3. Vid2Sim and its GPU add-ons

```bash
git clone https://github.com/Vid2Sim/Vid2Sim.git --recursive ~/Vid2Sim
git clone https://github.com/hkchengrex/Grounded-Segment-Anything.git ~/Grounded-Segment-Anything
bash <this repo>/01_vid2sim/scripts/apply_vid2sim_patches.sh
cd ~/Vid2Sim && pip install -e . --no-deps
pip install --no-build-isolation -e submodules/vid2sim-rasterizer
pip install --no-build-isolation ./submodules/simple-knn          # non-editable: editable install is not importable
pip install hatchling editables
pip install --no-build-isolation -e submodules/vid2sim-deva-segmentation
cd ~/Grounded-Segment-Anything && export AM_I_DOCKER=False BUILD_WITH_CUDA=True
pip install --no-build-isolation -e segment_anything
pip install --no-build-isolation -e GroundingDINO
pip install segment-anything-hq transformers==4.46.3 imageio plyfile aiofiles matplotlib tqdm s5cmd av2
pip install --no-build-isolation git+https://github.com/rahul-goel/fused-ssim/
```

Check: `python -c "import torch, diff_gauss, deva, groundingdino; from simple_knn._C import distCUDA2; print(torch.cuda.is_available())"`.

## 4. COLMAP and GLOMAP (separate environment)

The newest conda-forge COLMAP build fails with a missing or mismatched `libfaiss`; 3.11 works.

```bash
conda create -n sfm -y --override-channels -c conda-forge "colmap=3.11" glomap
conda activate vid2sim
conda env config vars set COLMAP=$HOME/miniconda3/envs/sfm/bin/colmap GLOMAP=$HOME/miniconda3/envs/sfm/bin/glomap
conda deactivate && conda activate vid2sim
```

## 5. Model weights for masking

DEVA looks in `~/Vid2Sim/submodules/ckpts/deva/`:

```bash
D=~/Vid2Sim/submodules/ckpts/deva; mkdir -p $D
R=https://github.com/hkchengrex/Tracking-Anything-with-DEVA/releases/download/v1.0
wget -nc -P $D $R/DEVA-propagation.pth $R/GroundingDINO_SwinT_OGC.py
wget -nc -P $D https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth
wget -nc -P $D https://huggingface.co/lkeab/hq-sam/resolve/main/sam_hq_vit_h.pth
```

## Problems met and fixes

| Symptom | Cause | Fix |
|---|---|---|
| `pip install -e .` installs torch 2.1.1+cu121 | version pin in `pyproject.toml` | unpin (patch 1), reinstall cu128 PyTorch, `PIP_CONSTRAINT` |
| `x86_64-conda-linux-gnu-c++ (14.3) is greater than the maximum required by CUDA 12.8` | conda pulled gcc 14 | `gcc_linux-64=13 gxx_linux-64=13` |
| rasterizer: `identifier "uint32_t" is undefined` | missing include | `#include <cstdint>` (patch 2) |
| `No module named 'simple_knn'` | editable install not importable | install non-editable |
| DEVA: `Cannot import 'hatchling.build'`, then `editables` | build backend missing with `--no-build-isolation` | `pip install hatchling editables` |
| `No module named 'groundingdino'`, then `'segment_anything_hq'` | DEVA depends on Grounded-SAM and HQ-SAM | install both (step 3) |
| GroundingDINO: `expression must have class type but it has type "c10::ScalarType"` | `Tensor.type()` API change | patch 6 |
| `'BertModel' object has no attribute 'get_extended_attention_mask'` | transformers 5.x | `transformers==4.46.3` |
| `colmap: ... libfaiss.so` / `undefined symbol ... faiss` | broken conda-forge build | `colmap=3.11` |
| mapper: `ExistsDir(*image_path)` | Vid2Sim's `run_sfm.py` reads `images/` for features but `inputs/` for mapping | `scripts/fix_sfm.sh` creates `inputs/` |
| `Reconstruction with 3 images`, `No good initial image pair found` | dashcam: forward motion, unknown focal length | `scripts/fix_sfm.sh` uses the Argoverse intrinsics + GLOMAP: 319/319 |
| `No module named 'fused_ssim'` | training dependency | `pip install git+https://github.com/rahul-goel/fused-ssim/` |
| Masks do nothing for cars | Vid2Sim prompts target sidewalk scenes | vehicle prompt (patch 4) |

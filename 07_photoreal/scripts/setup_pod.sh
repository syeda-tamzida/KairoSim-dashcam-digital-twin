#!/usr/bin/env bash
# One-shot setup of drivestudio/OmniRe on a RunPod "PyTorch 2.8" pod (H100 80 GB or A100 80 GB; not Blackwell).
#   cd /workspace && bash futures_bundle/setup_pod.sh 2>&1 | tee setup.log
# Expects /workspace/pgh_render_pack.tar (scene data + trained model). Takes about 15-25 minutes.
set -euo pipefail
B=/workspace/futures_bundle
cd /workspace

echo "== 1/6 CUDA 12.9 compiler (matches the template's PyTorch build)"
apt-get update -qq && apt-get install -y -qq cuda-toolkit-12-9 > /tmp/cuda_install.log 2>&1
/usr/local/cuda-12.9/bin/nvcc --version | tail -1

echo "== 2/6 Python 3.10 environment + PyTorch"
pip install -q uv
[ -d /workspace/venv ] || uv venv -q -p 3.10 /workspace/venv
set +u; source /workspace/venv/bin/activate; set -u
export CUDA_HOME=/usr/local/cuda-12.9 PATH=/usr/local/cuda-12.9/bin:$PATH MAX_JOBS=8 FORCE_CUDA=1
uv pip install -q torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu129
export TORCH_CUDA_ARCH_LIST=$(python -c "import torch; c=torch.cuda.get_device_capability(); print(f'{c[0]}.{c[1]}')")
echo "GPU arch $TORCH_CUDA_ARCH_LIST"
cat > /workspace/env.sh <<EOF
set +u; source /workspace/venv/bin/activate; set -u
export CUDA_HOME=/usr/local/cuda-12.9 PATH=/usr/local/cuda-12.9/bin:\$PATH TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST
EOF

echo "== 3/6 drivestudio + Python packages"
[ -d drivestudio ] || git clone -q --recursive https://github.com/ziyc/drivestudio.git
cd drivestudio
grep -v -E "^(torch==|torchvision==|xformers|--extra-index-url|numpy==|chumpy)" requirements.txt > req_pod.txt
uv pip install -q pip setuptools wheel ninja numpy==1.26.4 -r req_pod.txt
python -m pip install -q --no-build-isolation chumpy
SITE=$(python -c "import site; print(site.getsitepackages()[0])")
sed -i 's/^from numpy import bool, int, float, complex, object, unicode, str, nan, inf/from numpy import nan, inf/' "$SITE/chumpy/__init__.py"

echo "== 4/6 GPU extensions (gsplat, nvdiffrast, pytorch3d) - the slow part"
python -m pip install -q --no-build-isolation "git+https://github.com/nerfstudio-project/gsplat.git@v1.3.0"
python -m pip install -q --no-build-isolation "git+https://github.com/NVlabs/nvdiffrast.git"
python -m pip install -q --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git"
python -m pip install -q -e third_party/smplx

echo "== 5/6 patches, config, scene data and trained model"
sed -i 's/ and (args.resume_from is None)//' tools/train.py
sed -i 's/state_dict = torch.load(ckpt_path)$/state_dict = torch.load(ckpt_path, weights_only=False)/' models/trainers/base.py
cp "$B/omnire_pgh.yaml" configs/omnire_pgh.yaml
L=data/argoverse_train_list.txt; sed -i -e '$a\' "$L"
grep -q 02678d04-cc9f-3148-9f95-1ba66347dff9 "$L" || echo 02678d04-cc9f-3148-9f95-1ba66347dff9 >> "$L"
tar -xf /workspace/pgh_render_pack.tar data output

echo "== 6/6 check"
ls data/argoverse/processed/training/700 output/pittsburgh/full_30k
python -c "import torch, gsplat, nvdiffrast.torch, pytorch3d, smplx, chumpy, omegaconf; print('ALL OK | gsplat', gsplat.__version__, '| pytorch3d', pytorch3d.__version__, '| gpu', torch.cuda.get_device_name(0))"

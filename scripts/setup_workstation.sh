#!/usr/bin/env bash
# Prepare a fresh Linux GPU machine. Safe to run again: finished steps are skipped.
#   bash scripts/setup_workstation.sh [folder holding the lucid_part*.tar files]
# No sudo, and no changes to the account's shell settings.
cd "$(dirname "$0")/.." || exit 1
ROOT="$PWD"
EXTRA="${1:-}"
export PYTHONNOUSERSITE=1
say() { echo; echo "== $*"; }
die() { echo; echo "STOPPED: $*"; exit 1; }

PART1=da5c4adff97ae7b35a74266056d22e4b7d47ea47eddcd3a6eed4f744cd5e816a
PART2=fa5e8e8582845d26e22ecb77e65a06a51c298d29e738ecedde006b24dbb55eae
DACLIP=ea948854d4293f2d222ead043fd5b4090fba984c8e2db8656934d768dc4f8230

say "1/6 machine"
nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv || die "no NVIDIA driver found"
FREE=$(df -Pk . | awk 'NR==2 {print int($4/1048576)}')
echo "free disk: ${FREE} GB"
[ "$FREE" -ge 80 ] || die "80 GB of free disk is needed"

say "2/6 Python environment"
mkdir -p experiments
CONDA="$(command -v conda || true)"
for d in "$HOME/miniforge3" "$HOME/miniconda3" "$HOME/anaconda3" /opt/conda; do
  if [ -z "$CONDA" ] && [ -x "$d/bin/conda" ]; then CONDA="$d/bin/conda"; fi
done
if [ -z "$CONDA" ]; then
  echo "conda not found, installing Miniforge in $HOME/miniforge3"
  TMP="$(mktemp -d)"
  curl -fL -o "$TMP/miniforge.sh" https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh \
    && bash "$TMP/miniforge.sh" -b -p "$HOME/miniforge3" || die "Miniforge could not be installed"
  CONDA="$HOME/miniforge3/bin/conda"
fi
BASE="$("$CONDA" info --base)"
PY="$BASE/envs/lucid/bin/python"
if [ ! -x "$PY" ]; then
  "$CONDA" create -y -n lucid -c conda-forge --override-channels python=3.9 pip || die "conda environment failed"
fi
if ! "$PY" -c "import torch, torchvision, pyiqa, clip, timm, cv2, mat73, skimage, ftfy, regex, tensorboard, gdown, yaml" 2>/dev/null; then
  CONS="$(mktemp)"
  # Constraints also reach the isolated builds; openai-clip needs pkg_resources.
  printf 'setuptools<70\nnumpy==1.26.3\ntorch==2.1.2\ntorchvision==0.16.2\nopencv-python==4.9.0.80\n' > "$CONS"
  export PIP_CONSTRAINT="$CONS"
  "$PY" -m pip install -q "pip==24.2" "setuptools<70" wheel || die "pip setup failed"
  "$PY" -m pip install torch==2.1.2 torchvision==0.16.2 numpy==1.26.3 opencv-python==4.9.0.80 timm==0.9.12 \
    transformers==4.37.2 "huggingface_hub<0.26" safetensors scipy==1.13.1 scikit-image==0.22.0 matplotlib==3.8.4 \
    pandas==2.2.3 pillow==10.4.0 einops tqdm pyyaml addict future lmdb requests tensorboard yapf ftfy regex h5py \
    mat73 gdown pyiqa==0.1.10 || die "Python packages failed"
  unset PIP_CONSTRAINT
fi
# Make the two packages importable without building them.
SITE="$("$PY" -c 'import site; print(site.getsitepackages()[0])')"
printf '%s\n%s\n' "$ROOT" "$ROOT/basicsr_modified" > "$SITE/lucid.pth"
if [ ! -f basicsr_modified/basicsr/version.py ]; then
  printf "__version__ = '1.4.2'\n__gitsha__ = 'unknown'\nversion_info = (1, 4, 2)\n" > basicsr_modified/basicsr/version.py
fi
"$PY" -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, 'on', torch.cuda.get_device_name(0))" \
  || die "PyTorch cannot use the GPU; the driver may be older than 525"
echo "$PY" > experiments/python_path
git submodule update --init third_party/HazeFlow third_party/PRISM || die "HazeFlow or PRISM could not be cloned"

say "3/6 DA-CLIP weights"
good() { [ -f "$1" ] && [ "$(sha256sum "$1" | cut -d' ' -f1)" = "$2" ]; }
if ! good daclip_ViT-B-32.pt "$DACLIP"; then
  "$PY" -m gdown 1bIlKYouxwizQXbud7SXd5F5oOyoHFH4x -O daclip_ViT-B-32.pt
  good daclip_ViT-B-32.pt "$DACLIP" || die "daclip_ViT-B-32.pt is missing or differs from yours; copy it from the Mac into $ROOT"
fi
echo ok

say "4/6 metric weights"
if [ ! -f experiments/.metrics_ready ]; then
  "$PY" init_modules.py 2>&1 | grep -iE "successfully|failed"
  CUDA_VISIBLE_DEVICES=-1 HF_HUB_OFFLINE=True "$PY" -c "
import pyiqa
for m in ('musiq', 'nima', 'brisque', 'lpips', 'psnr', 'ssim'):
    pyiqa.create_metric(m, device='cpu')
import torchvision; torchvision.models.vgg19(weights='IMAGENET1K_V1')" >/dev/null || die "a metric is not available offline"
  touch experiments/.metrics_ready
fi
echo ok

say "5/6 datasets"
unpack() {  # name, checksum -> 0 when unpacked
  [ -f "experiments/.$1" ] && return 0
  for d in "$EXTRA" "$ROOT" "$ROOT/.." "$HOME/Downloads" "$HOME/Desktop" "$HOME"; do
    if [ -n "$d" ] && [ -f "$d/$1.tar" ]; then
      if good "$d/$1.tar" "$2"; then
        tar -xf "$d/$1.tar" -C "$ROOT" && touch "experiments/.$1" && echo "$1 unpacked" && return 0
      fi
      echo "$d/$1.tar is incomplete. Is it still copying?"
    fi
  done
  return 1
}
P1=0; P2=0
unpack lucid_part1 "$PART1" && P1=1
unpack lucid_part2 "$PART2" && P2=1

say "6/6 code check"
"$PY" tests/test_lucid_v2.py || die "unit tests failed"
"$PY" -c "
import sys; sys.path.insert(0, 'corun_colabator')
import corun_colabator.archs, corun_colabator.data, corun_colabator.models, corun_colabator.losses
print('PASS training code imports')" 2>&1 | tail -n 15 | tee experiments/import_check.txt
grep -q "PASS training code imports" experiments/import_check.txt || die "the training code does not import"

echo
[ "$P1" = 1 ] || die "lucid_part1.tar is not here yet. Copy it, then run this script again."
[ "$P2" = 1 ] || echo "NOTE: lucid_part2.tar (test sets) is not here yet. Training can start; run this script again once it is copied."
echo "READY. Start with: bash scripts/start_ablation.sh 47"

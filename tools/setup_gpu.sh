#!/usr/bin/env bash
# Prepare a rented Linux GPU machine for the video stage.
#
#   bash setup_gpu.sh              LTX-2.5 only (about 40 GB)
#   bash setup_gpu.sh --with-qwen  also the Qwen image editor (about 30 GB more)
#
# Needs an NVIDIA card with 32 GB (24 GB may work, but slowly). Safe to run again:
# finished downloads are kept. ComfyUI listens on this machine only, because it has no
# login. Reach it from your computer through an SSH tunnel.
set -euo pipefail

ROOT="${ROOT:-/workspace}"
COMFY="$ROOT/ComfyUI"
COMFY_COMMIT="b1236404b5548be324833da7504bf4152eface82"
PORT=8188
WITH_QWEN=false
[[ "${1:-}" == "--with-qwen" ]] && WITH_QWEN=true

say() { printf '\n== %s\n' "$*"; }
fail() { printf 'error: %s\n' "$*" >&2; exit 1; }

say "Checking the machine"
command -v nvidia-smi >/dev/null || fail "No NVIDIA GPU found."
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
(( VRAM_MB >= 23000 )) || fail "This card has ${VRAM_MB} MB. LTX-2.5 needs at least 24 GB."
RAM_GB=$(awk '/MemTotal/ {print int($2 / 1048576)}' /proc/meminfo)
(( RAM_GB >= 48 )) || echo "warning: only ${RAM_GB} GB of RAM. Loading may be slow or fail; 64 GB is safer."
mkdir -p "$ROOT"
NEED_GB=60; $WITH_QWEN && NEED_GB=90
FREE_GB=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)
[[ -d "$COMFY/models/diffusion_models" ]] || (( FREE_GB >= NEED_GB )) \
  || fail "Only ${FREE_GB} GB free in $ROOT. Rent at least ${NEED_GB} GB of disk."

# LTX-2.5 is gated. Accept its terms on Hugging Face, then use a read-only token.
# The token is typed here and never written to disk by this script.
if [[ -z "${HF_TOKEN:-}" ]]; then
  read -rsp "Hugging Face read token (hidden): " HF_TOKEN; echo
fi
export HF_TOKEN

say "Installing ComfyUI"
[[ -d "$COMFY/.git" ]] || git clone -q https://github.com/comfyanonymous/ComfyUI.git "$COMFY"
git -C "$COMFY" fetch -q origin "$COMFY_COMMIT"
git -C "$COMFY" checkout -q "$COMFY_COMMIT"
command -v uv >/dev/null || python3 -m pip install -q uv
PY="$COMFY/.venv/bin/python"
[[ -x "$PY" ]] || uv venv -q --python 3.12 "$COMFY/.venv"
uv pip install -q --python "$PY" "torch>=2.10,<2.11" torchvision "torchaudio>=2.10,<2.11" \
  --index-url https://download.pytorch.org/whl/cu128
uv pip install -q --python "$PY" -r "$COMFY/requirements.txt" huggingface_hub
"$PY" -c 'import torch; assert torch.cuda.is_available(), "PyTorch cannot see the GPU"'

say "Downloading LTX-2.5"
HF="$COMFY/.venv/bin/hf"
# The repository uses the same folder names as ComfyUI, so files land in the right place.
"$HF" download Lightricks/LTX-2.5 \
  diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors \
  text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors \
  vae/ltx-2.5-video-vae-bf16.safetensors \
  vae/ltx-2.5-audio-vae-bf16.safetensors \
  latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors \
  --local-dir "$COMFY/models"

if $WITH_QWEN; then
  say "Downloading Qwen-Image-Edit-2511"
  STAGE="$ROOT/qwen_download"
  "$HF" download Comfy-Org/Qwen-Image-Edit_ComfyUI \
    split_files/diffusion_models/qwen_image_edit_2511_int8_convrot.safetensors --local-dir "$STAGE"
  "$HF" download Comfy-Org/Qwen-Image_ComfyUI \
    split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors \
    split_files/vae/qwen_image_vae.safetensors --local-dir "$STAGE"
  for kind in diffusion_models text_encoders vae; do
    ln -sf "$STAGE/split_files/$kind/"*.safetensors "$COMFY/models/$kind/"
  done
fi
unset HF_TOKEN

say "Starting ComfyUI"
if curl -sf "http://127.0.0.1:$PORT/system_stats" >/dev/null; then
  echo "Already running."
else
  cd "$COMFY"
  nohup "$PY" main.py --listen 127.0.0.1 --port "$PORT" --reserve-vram 1 > "$ROOT/comfyui.log" 2>&1 &
  for _ in $(seq 60); do
    curl -sf "http://127.0.0.1:$PORT/system_stats" >/dev/null && break
    sleep 2
  done
  curl -sf "http://127.0.0.1:$PORT/system_stats" >/dev/null \
    || { tail -30 "$ROOT/comfyui.log"; fail "ComfyUI did not start."; }
fi
echo "Ready. Remember to stop the machine when you are done: it costs money while it is on."

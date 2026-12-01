#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_DIR="/workspace"
BIN_DIR="${WORKSPACE_DIR}/bin"
PYTHON_DIR="${WORKSPACE_DIR}/python"
VENV_DIR="${WORKSPACE_DIR}/venv"
CACHE_DIR="${WORKSPACE_DIR}/.cache"
DL_TMP_DIR="${CACHE_DIR}/dl_tmp"
LOGS_DIR="${WORKSPACE_DIR}/logs"
COMFY_DIR="${WORKSPACE_DIR}/ComfyUI"
CUSTOM_NODES_DIR="${COMFY_DIR}/custom_nodes"
MODELS_DIR="${COMFY_DIR}/models"

TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
PYTHON_VERSION="${PYTHON_VERSION:-3.11}"

log() {
  printf '[%s] %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*"
}

die() {
  log "ERROR: $*" >&2
  exit 1
}

if [ ! -d "${WORKSPACE_DIR}" ]; then
  die "${WORKSPACE_DIR} does not exist."
fi
if [ ! -w "${WORKSPACE_DIR}" ]; then
  die "${WORKSPACE_DIR} is not writable."
fi

mkdir -p "${BIN_DIR}" "${PYTHON_DIR}" "${CACHE_DIR}/uv" "${CACHE_DIR}/huggingface" "${DL_TMP_DIR}" \
  "${LOGS_DIR}" "${WORKSPACE_DIR}/webui" "${WORKSPACE_DIR}/workflows" "${WORKSPACE_DIR}/docs"

exec > >(tee -a "${LOGS_DIR}/bootstrap.log") 2>&1

log "=== Qwen-Image-2.1 & Wan 2.2 Setup Started ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
df -h "${WORKSPACE_DIR}"

export PATH="${BIN_DIR}:${PATH}"
export UV_PYTHON_INSTALL_DIR="${PYTHON_DIR}"
export UV_PYTHON_PREFERENCE="only-managed"
export UV_CACHE_DIR="${CACHE_DIR}/uv"
export HF_HOME="${CACHE_DIR}/huggingface"
export HF_HUB_CACHE="${DL_TMP_DIR}/hf_cache"
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_ENABLE_HF_TRANSFER=1

if [ ! -x "${BIN_DIR}/uv" ]; then
  log "Installing uv into ${BIN_DIR}..."
  uv_installer="${DL_TMP_DIR}/uv-install.sh"
  rm -f "${uv_installer}" "${uv_installer}.part"
  curl -fL --retry 3 --retry-delay 3 "https://astral.sh/uv/install.sh" -o "${uv_installer}.part"
  mv -f "${uv_installer}.part" "${uv_installer}"
  UV_UNMANAGED_INSTALL="${BIN_DIR}" sh "${uv_installer}"
  rm -f "${uv_installer}"
fi

log "Installing standalone Python ${PYTHON_VERSION} into ${PYTHON_DIR}..."
"${BIN_DIR}/uv" python install "${PYTHON_VERSION}"

if [ ! -x "${VENV_DIR}/bin/python" ]; then
  log "Creating virtual environment at ${VENV_DIR}..."
  "${BIN_DIR}/uv" venv --python "${PYTHON_VERSION}" "${VENV_DIR}"
fi

VENV_PY="${VENV_DIR}/bin/python"
log "Python version in venv: $("${VENV_PY}" --version)"

log "Installing PyTorch (${TORCH_INDEX_URL}), gradio, requests, pillow, huggingface_hub[cli], hf_transfer..."
"${BIN_DIR}/uv" pip install --python "${VENV_PY}" --upgrade \
  torch torchvision torchaudio --index-url "${TORCH_INDEX_URL}"
"${BIN_DIR}/uv" pip install --python "${VENV_PY}" --upgrade \
  "gradio>=5.0.0" "requests>=2.32.0" "pillow>=10.0.0" "huggingface_hub[cli]>=0.30.0" "hf_transfer"

if [ ! -d "${COMFY_DIR}/.git" ]; then
  log "Cloning ComfyUI into ${COMFY_DIR}..."
  git clone --depth 1 "https://github.com/comfyanonymous/ComfyUI.git" "${COMFY_DIR}"
else
  log "ComfyUI already present at ${COMFY_DIR}; skipping clone."
fi

log "Installing ComfyUI requirements..."
"${BIN_DIR}/uv" pip install --python "${VENV_PY}" -r "${COMFY_DIR}/requirements.txt"

mkdir -p "${CUSTOM_NODES_DIR}" \
  "${MODELS_DIR}/diffusion_models" \
  "${MODELS_DIR}/text_encoders" \
  "${MODELS_DIR}/vae" \
  "${MODELS_DIR}/loras" \
  "${MODELS_DIR}/loras/wan22/high" \
  "${MODELS_DIR}/loras/wan22/low"

install_custom_node() {
  local name="$1"
  local url="$2"
  local target="${CUSTOM_NODES_DIR}/${name}"
  if [ ! -d "${target}/.git" ]; then
    log "Cloning custom node ${name}..."
    git clone --depth 1 "${url}" "${target}"
  else
    log "Custom node ${name} already present; skipping clone."
  fi
  if [ -f "${target}/requirements.txt" ]; then
    log "Installing requirements for ${name}..."
    "${BIN_DIR}/uv" pip install --python "${VENV_PY}" -r "${target}/requirements.txt"
  fi
}

install_custom_node "ComfyUI-Manager" "https://github.com/Comfy-Org/ComfyUI-Manager.git"
install_custom_node "rgthree-comfy" "https://github.com/rgthree/rgthree-comfy.git"

resolve_hf_repo_path() {
  local repo_id="$1"
  local wanted_filename="$2"
  local fallback_hint="${3:-}"
  "${VENV_PY}" - "${repo_id}" "${wanted_filename}" "${fallback_hint}" <<'PY'
import json
import os
import sys
import urllib.request

repo_id, wanted, hint = sys.argv[1], sys.argv[2], sys.argv[3]
url = f"https://huggingface.co/api/models/{repo_id}/tree/main?recursive=true"
req = urllib.request.Request(url, headers={"User-Agent": "runpod-setup/1.0"})
with urllib.request.urlopen(req, timeout=30) as resp:
    items = json.loads(resp.read().decode("utf-8"))

files = [item["path"] for item in items if item.get("type") == "file"]
for p in files:
    if os.path.basename(p) == wanted:
        print(p)
        sys.exit(0)

st_files = [p for p in files if p.lower().endswith(".safetensors")]
if hint:
    hint_l = hint.lower()
    if hint_l == "non_turbo":
        cands = [p for p in st_files if "turbo" not in p.lower()]
    else:
        cands = [p for p in st_files if hint_l in p.lower()]
    if len(cands) == 1:
        print(cands[0])
        sys.exit(0)
    if cands:
        print(cands[0])
        sys.exit(0)

sys.exit(1)
PY
}

download_hf_file() {
  local repo_id="$1"
  local wanted_filename="$2"
  local dest_path="$3"
  local fallback_hint="${4:-}"
  local min_bytes=10485760
  local dest_dir
  dest_dir="$(dirname "${dest_path}")"

  if [ ! -d "${dest_dir}" ]; then
    die "Destination directory does not exist: ${dest_dir}"
  fi

  if [ -f "${dest_path}" ]; then
    local existing_size
    existing_size=$(stat -c%s "${dest_path}")
    if [ "${existing_size}" -ge "${min_bytes}" ]; then
      log "SKIP (exists, ${existing_size} bytes): ${dest_path}"
      return 0
    fi
  fi

  local repo_path
  if ! repo_path="$(resolve_hf_repo_path "${repo_id}" "${wanted_filename}" "${fallback_hint}")"; then
    die "Could not resolve ${wanted_filename} (hint=${fallback_hint}) in Hugging Face repo ${repo_id}"
  fi
  log "Resolved ${repo_id} -> ${repo_path}"

  local stage_dir="${DL_TMP_DIR}/stage_$(basename "${dest_path}")"
  local part_path="${dest_path}.part"
  rm -rf "${stage_dir}" "${part_path}" "${HF_HUB_CACHE}"
  mkdir -p "${stage_dir}" "${HF_HUB_CACHE}"

  local hf_bin="${VENV_DIR}/bin/hf"
  local downloaded=0
  if [ -x "${hf_bin}" ]; then
    log "Downloading ${repo_id}/${repo_path} via hf download..."
    if "${hf_bin}" download "${repo_id}" "${repo_path}" --local-dir "${stage_dir}"; then
      local staged_file="${stage_dir}/${repo_path}"
      if [ -f "${staged_file}" ] && [ "$(stat -c%s "${staged_file}")" -ge "${min_bytes}" ]; then
        mv -f "${staged_file}" "${part_path}"
        mv -f "${part_path}" "${dest_path}"
        downloaded=1
      fi
    fi
  fi

  rm -rf "${stage_dir}" "${HF_HUB_CACHE}"

  if [ "${downloaded}" -eq 0 ]; then
    local url="https://huggingface.co/${repo_id}/resolve/main/${repo_path}"
    log "Downloading ${url} via curl -fL to .part..."
    if ! curl -fL --retry 3 --retry-delay 5 "${url}" -o "${part_path}"; then
      rm -f "${part_path}"
      die "Download failed for ${repo_id}/${repo_path}"
    fi
    local sz
    sz=$(stat -c%s "${part_path}")
    if [ "${sz}" -lt "${min_bytes}" ]; then
      rm -f "${part_path}"
      die "Downloaded file too small (${sz} bytes): ${repo_id}/${repo_path}"
    fi
    mv -f "${part_path}" "${dest_path}"
  fi

  log "Saved ${dest_path} ($(du -h "${dest_path}" | cut -f1))"
}

# Qwen-Image-2.1 models
download_hf_file "Comfy-Org/Qwen-Image-2.1" "qwen_image_2.1_bf16.safetensors" "${MODELS_DIR}/diffusion_models/qwen_image_2.1_bf16.safetensors"
download_hf_file "Comfy-Org/Qwen-Image-2.1" "qwen_image_2.1_int8_convrot.safetensors" "${MODELS_DIR}/diffusion_models/qwen_image_2.1_int8_convrot.safetensors"
download_hf_file "Comfy-Org/Qwen-Image-2.1" "qwen3vl_8b_int8_convrot.safetensors" "${MODELS_DIR}/text_encoders/qwen3vl_8b_int8_convrot.safetensors"
download_hf_file "Comfy-Org/Qwen-Image-2.1" "qwen_image_2.1_vae_bf16.safetensors" "${MODELS_DIR}/vae/qwen_image_2.1_vae_bf16.safetensors"
download_hf_file "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1" "chatrlabs-omni-lora-v0.1-bf16.safetensors" "${MODELS_DIR}/loras/chatrlabs-omni-lora-v0.1-bf16.safetensors" "non_turbo"
download_hf_file "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1" "chatrlabs-omni-turbo-8step-fp32.safetensors" "${MODELS_DIR}/loras/chatrlabs-omni-turbo-8step-fp32.safetensors" "turbo"

# Wan 2.2 I2V 14B FP8 models
download_hf_file "Comfy-Org/Wan_2.2_ComfyUI_Repackaged" "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors" "${MODELS_DIR}/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"
download_hf_file "Comfy-Org/Wan_2.2_ComfyUI_Repackaged" "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors" "${MODELS_DIR}/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"
download_hf_file "Comfy-Org/Wan_2.2_ComfyUI_Repackaged" "umt5_xxl_fp8_e4m3fn_scaled.safetensors" "${MODELS_DIR}/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"
download_hf_file "Comfy-Org/Wan_2.2_ComfyUI_Repackaged" "wan_2.1_vae.safetensors" "${MODELS_DIR}/vae/wan_2.1_vae.safetensors"
download_hf_file "Comfy-Org/Wan_2.2_ComfyUI_Repackaged" "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors" "${MODELS_DIR}/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors"
download_hf_file "Comfy-Org/Wan_2.2_ComfyUI_Repackaged" "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors" "${MODELS_DIR}/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors"

rm -rf "${DL_TMP_DIR}" "${CACHE_DIR}/uv"
mkdir -p "${DL_TMP_DIR}"

if [ -f "${WORKSPACE_DIR}/start.sh" ]; then
  chmod +x "${WORKSPACE_DIR}/start.sh"
fi

log "=== Disk & Model Inventory ==="
df -h "${WORKSPACE_DIR}"
ls -lh "${MODELS_DIR}/diffusion_models" "${MODELS_DIR}/text_encoders" "${MODELS_DIR}/vae" "${MODELS_DIR}/loras"
log "=== Qwen-Image-2.1 & Wan 2.2 Setup Completed Successfully ==="

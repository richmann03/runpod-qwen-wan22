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

FLUX_FILL_REPO="${FLUX_FILL_REPO:-camenduru/FLUX.1-dev}"
FLUX_FILL_FILE="${FLUX_FILL_FILE:-flux1-fill-dev-fp8.safetensors}"
TEXT_ENCODER_REPO="${TEXT_ENCODER_REPO:-comfyanonymous/flux_text_encoders}"
CLIP_L_FILE="${CLIP_L_FILE:-clip_l.safetensors}"
T5XXL_FP8_FILE="${T5XXL_FP8_FILE:-t5xxl_fp8_e4m3fn.safetensors}"
VAE_REPO="${VAE_REPO:-black-forest-labs/FLUX.1-schnell}"
VAE_FILE="${VAE_FILE:-ae.safetensors}"

log() {
  printf '[%s] %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*"
}

die() {
  log "ERROR: $*" >&2
  exit 1
}

# 1. Check /workspace existence and writability before any write or download
if [ ! -d "${WORKSPACE_DIR}" ]; then
  die "${WORKSPACE_DIR} does not exist. Attach the Network Volume at /workspace first."
fi
if [ ! -w "${WORKSPACE_DIR}" ]; then
  die "${WORKSPACE_DIR} is not writable."
fi

mkdir -p "${BIN_DIR}" "${PYTHON_DIR}" "${CACHE_DIR}/uv" "${CACHE_DIR}/huggingface" "${DL_TMP_DIR}" \
  "${LOGS_DIR}" "${WORKSPACE_DIR}/webui" "${WORKSPACE_DIR}/workflows" "${WORKSPACE_DIR}/docs"

exec > >(tee -a "${LOGS_DIR}/bootstrap.log") 2>&1

log "=== Bootstrap started ==="
df -h "${WORKSPACE_DIR}"
findmnt "${WORKSPACE_DIR}" || true

# Load /workspace/.env if present without overwriting existing env vars or printing values
if [ -f "${WORKSPACE_DIR}/.env" ]; then
  while IFS= read -r raw_line || [ -n "${raw_line}" ]; do
    line="${raw_line#"${raw_line%%[![:space:]]*}"}"
    [ -z "${line}" ] && continue
    case "${line}" in
      \#*) continue ;;
      export\ *) line="${line#export }" ;;
    esac
    case "${line}" in
      *=*)
        key="${line%%=*}"
        val="${line#*=}"
        key="${key%"${key##*[![:space:]]}"}"
        val="${val#"${val%%[![:space:]]*}"}"
        val="${val%"${val##*[![:space:]]}"}"
        if [[ "${val}" =~ ^\".*\"$ ]] || [[ "${val}" =~ ^\'.*\'$ ]]; then
          val="${val:1:${#val}-2}"
        fi
        if [ -n "${key}" ] && [ -z "${!key:-}" ]; then
          export "${key}=${val}"
        fi
        ;;
    esac
  done < "${WORKSPACE_DIR}/.env"
  log "Loaded unset environment variables from ${WORKSPACE_DIR}/.env"
fi

# 2. Install uv and standalone Python under /workspace/python + /workspace/venv
export PATH="${BIN_DIR}:${PATH}"
export UV_PYTHON_INSTALL_DIR="${PYTHON_DIR}"
export UV_PYTHON_PREFERENCE="only-managed"
export UV_CACHE_DIR="${CACHE_DIR}/uv"
export HF_HOME="${CACHE_DIR}/huggingface"
export HF_HUB_DISABLE_TELEMETRY=1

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

log "Installing PyTorch (${TORCH_INDEX_URL}), gradio, requests, pillow, huggingface_hub[cli]..."
"${BIN_DIR}/uv" pip install --python "${VENV_PY}" --upgrade \
  torch torchvision torchaudio --index-url "${TORCH_INDEX_URL}"
"${BIN_DIR}/uv" pip install --python "${VENV_PY}" --upgrade \
  "gradio>=5.0.0" "requests>=2.32.0" "pillow>=10.0.0" "huggingface_hub[cli]>=0.30.0"

# 3. Clone ComfyUI and required custom nodes (no Depth-ControlNet, no safety checker)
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
  "${MODELS_DIR}/loras"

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
install_custom_node "ComfyUI-Florence2" "https://github.com/kijai/ComfyUI-Florence2.git"
install_custom_node "ComfyUI-segment-anything-2" "https://github.com/kijai/ComfyUI-segment-anything-2.git"
install_custom_node "ComfyUI-Inpaint-CropAndStitch" "https://github.com/lquesada/ComfyUI-Inpaint-CropAndStitch.git"
install_custom_node "rgthree-comfy" "https://github.com/rgthree/rgthree-comfy.git"

# 4. Atomic model downloads via hf download or curl -fL with .part staging
download_hf_file() {
  local repo_id="$1"
  local filename="$2"
  local dest_path="$3"
  local dest_dir
  dest_dir="$(dirname "${dest_path}")"

  if [ ! -d "${dest_dir}" ]; then
    die "Destination directory does not exist: ${dest_dir}"
  fi
  if [ -s "${dest_path}" ]; then
    log "Model already exists ($(du -h "${dest_path}" | cut -f1)): ${dest_path}"
    return 0
  fi

  local part_path="${dest_path}.part"
  local stage_dir="${DL_TMP_DIR}/$(basename "${dest_path}").stage"
  rm -rf "${stage_dir}" "${part_path}"
  mkdir -p "${stage_dir}"

  local hf_bin="${VENV_DIR}/bin/hf"
  if [ -x "${hf_bin}" ]; then
    log "Downloading ${repo_id}/${filename} via hf download..."
    if "${hf_bin}" download "${repo_id}" "${filename}" --local-dir "${stage_dir}"; then
      local staged_file="${stage_dir}/${filename}"
      if [ -s "${staged_file}" ]; then
        mv -f "${staged_file}" "${part_path}"
        mv -f "${part_path}" "${dest_path}"
        rm -rf "${stage_dir}"
        log "Saved ${dest_path} ($(du -h "${dest_path}" | cut -f1))"
        return 0
      fi
    fi
    log "hf download failed or did not yield ${filename}; trying curl -fL fallback..."
    rm -rf "${stage_dir}" "${part_path}"
  fi

  local url="https://huggingface.co/${repo_id}/resolve/main/${filename}"
  local -a curl_args=(-fL --retry 3 --retry-delay 5)
  if [ -n "${HF_TOKEN:-}" ]; then
    curl_args+=(-H "Authorization: Bearer ${HF_TOKEN}")
  fi

  log "Downloading ${url} via curl -fL to .part..."
  if ! curl "${curl_args[@]}" "${url}" -o "${part_path}"; then
    rm -f "${part_path}"
    die "Download failed for ${repo_id}/${filename}. If gated (HTTP 401/403), accept model terms on Hugging Face and set HF_TOKEN."
  fi

  if [ ! -s "${part_path}" ]; then
    rm -f "${part_path}"
    die "Downloaded file is empty: ${part_path}"
  fi

  mv -f "${part_path}" "${dest_path}"
  log "Saved ${dest_path} ($(du -h "${dest_path}" | cut -f1))"
}

download_hf_file "${FLUX_FILL_REPO}" "${FLUX_FILL_FILE}" "${MODELS_DIR}/diffusion_models/flux1-fill-dev-fp8.safetensors"
download_hf_file "${TEXT_ENCODER_REPO}" "${CLIP_L_FILE}" "${MODELS_DIR}/text_encoders/clip_l.safetensors"
download_hf_file "${TEXT_ENCODER_REPO}" "${T5XXL_FP8_FILE}" "${MODELS_DIR}/text_encoders/t5xxl_fp8_e4m3fn.safetensors"
download_hf_file "${VAE_REPO}" "${VAE_FILE}" "${MODELS_DIR}/vae/ae.safetensors"

if [ -f "${WORKSPACE_DIR}/start.sh" ]; then
  chmod +x "${WORKSPACE_DIR}/start.sh"
fi

log "Model inventory:"
ls -lh "${MODELS_DIR}/diffusion_models" "${MODELS_DIR}/text_encoders" "${MODELS_DIR}/vae"
log "=== Bootstrap completed successfully ==="

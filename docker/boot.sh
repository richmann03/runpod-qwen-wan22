#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_DIR="/workspace"
LOGS_DIR="${WORKSPACE_DIR}/logs"
VENV_PY="/opt/venv/bin/python"
COMFY_DIR="/opt/ComfyUI"
COMFY_MAIN="${COMFY_DIR}/main.py"
WEBUI_APP="/opt/app/webui/app.py"

COMFYUI_HOST="${COMFYUI_HOST:-0.0.0.0}"
COMFYUI_PORT="${COMFYUI_PORT:-8188}"
COMFYUI_PROBE_URL="http://127.0.0.1:${COMFYUI_PORT}/system_stats"
COMFYUI_READY_TIMEOUT="${COMFYUI_READY_TIMEOUT:-360}"

GRADIO_HOST="${GRADIO_HOST:-0.0.0.0}"
GRADIO_PORT="${GRADIO_PORT:-7860}"

if [ ! -d "${WORKSPACE_DIR}" ]; then
  echo "ERROR: ${WORKSPACE_DIR} does not exist." >&2
  exit 1
fi

mkdir -p \
  "${LOGS_DIR}" \
  "${WORKSPACE_DIR}/ComfyUI/models/diffusion_models" \
  "${WORKSPACE_DIR}/ComfyUI/models/text_encoders" \
  "${WORKSPACE_DIR}/ComfyUI/models/vae" \
  "${WORKSPACE_DIR}/ComfyUI/models/loras" \
  "${WORKSPACE_DIR}/ComfyUI/models/latent_upscale_models" \
  "${WORKSPACE_DIR}/ComfyUI/models/face_fix" \
  "${WORKSPACE_DIR}/ComfyUI/models/LLM" \
  "${WORKSPACE_DIR}/ComfyUI/models/sam2" \
  "${WORKSPACE_DIR}/output" \
  "${WORKSPACE_DIR}/input" \
  "${WORKSPACE_DIR}/.cache/huggingface" \
  "${WORKSPACE_DIR}/.cache/torch" \
  "${WORKSPACE_DIR}/.cache/gradio" \
  "${WORKSPACE_DIR}/.cache/dl_tmp" \
  "${WORKSPACE_DIR}/.ui_state"

START_LOG="${LOGS_DIR}/start.log"
log() {
  printf '[%s] %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*" | tee -a "${START_LOG}"
}

ensure_symlink() {
  local link_path="$1"
  local target_path="$2"
  if [ -L "${link_path}" ]; then
    local current_target
    current_target="$(readlink "${link_path}" || true)"
    if [ "${current_target}" = "${target_path}" ]; then
      return 0
    fi
    rm -f "${link_path}"
  elif [ -e "${link_path}" ]; then
    rm -rf "${link_path}"
  fi
  ln -s "${target_path}" "${link_path}"
}

ensure_symlink "${COMFY_DIR}/models" "${WORKSPACE_DIR}/ComfyUI/models"
ensure_symlink "${COMFY_DIR}/output" "${WORKSPACE_DIR}/output"
ensure_symlink "${COMFY_DIR}/input" "${WORKSPACE_DIR}/input"

log "Checking & auto-downloading models into ${WORKSPACE_DIR}/ComfyUI/models..."
"${VENV_PY}" /opt/app/download_models.py >> "${LOGS_DIR}/download.log" 2>&1
log "Model auto-download finished."

export PATH="/opt/uv:/opt/venv/bin:${PATH}"
export HF_HOME="${WORKSPACE_DIR}/.cache/huggingface"
export HF_HUB_DISABLE_TELEMETRY=1
export HF_XET_HIGH_PERFORMANCE=1
export TORCH_HOME="${WORKSPACE_DIR}/.cache/torch"
export GRADIO_TEMP_DIR="${WORKSPACE_DIR}/.cache/gradio"
export UI_STATE_DIR="${WORKSPACE_DIR}/.ui_state"
export COMFYUI_URL="http://127.0.0.1:${COMFYUI_PORT}"
export LORAS_DIR="${WORKSPACE_DIR}/ComfyUI/models/loras"
export DIFFUSION_MODELS_DIR="${WORKSPACE_DIR}/ComfyUI/models/diffusion_models"
export FACE_FIX_MODELS_DIR="${WORKSPACE_DIR}/ComfyUI/models/face_fix"
export QWEN_WORKFLOW_PATH="/opt/app/workflows/qwen_21_edit_api.json"
export WORKFLOW_PATH="/opt/app/workflows/qwen_21_edit_api.json"
export GRADIO_HOST
export GRADIO_PORT

is_pid_matching() {
  local pid_file="$1"
  local pattern="$2"
  [ -f "${pid_file}" ] || return 1
  local pid
  pid="$(cat "${pid_file}" 2>/dev/null || true)"
  [[ "${pid}" =~ ^[0-9]+$ ]] || return 1
  kill -0 "${pid}" 2>/dev/null || return 1
  if [ -r "/proc/${pid}/cmdline" ]; then
    tr '\0' ' ' < "/proc/${pid}/cmdline" | grep -Fq "${pattern}"
  else
    return 0
  fi
}

# 0. Guard against upstream ComfyUI HostFrames uint8/float32 mismatch when aimdo mmap fallback splits frames/alphas
"${VENV_PY}" - <<'PY'
import os, pathlib, py_compile

target = pathlib.Path("/opt/ComfyUI/comfy_api/latest/_input_impl/video_types.py")
if target.is_file():
    text = target.read_text(encoding="utf-8")
    old = (
        "    def append(self, frame: np.ndarray) -> None:\n"
        "        self.shape = self.shape or frame.shape\n"
        "        address = self.hostbuf.extend(frame.nbytes, reallocate=self.count == 0, register=False)\n"
        "        row = (ctypes.c_uint8 * frame.nbytes).from_address(address)\n"
        "        np.copyto(np.frombuffer(row, dtype=np.float32).reshape(self.shape), frame)\n"
        "        self.count += 1"
    )
    new = (
        "    def append(self, frame: np.ndarray) -> None:\n"
        "        if frame.dtype == np.uint8:\n"
        "            frame = np.divide(frame, 255.0, dtype=np.float32)\n"
        "        elif frame.dtype != np.float32:\n"
        "            frame = frame.astype(np.float32, copy=False)\n"
        "        self.shape = self.shape or frame.shape\n"
        "        address = self.hostbuf.extend(frame.nbytes, reallocate=self.count == 0, register=False)\n"
        "        row = (ctypes.c_uint8 * frame.nbytes).from_address(address)\n"
        "        np.copyto(np.frombuffer(row, dtype=np.float32).reshape(self.shape), frame)\n"
        "        self.count += 1"
    )
    if old in text:
        part = target.with_suffix(".py.part")
        part.write_text(text.replace(old, new, 1), encoding="utf-8")
        py_compile.compile(str(part), doraise=True)
        os.replace(part, target)
PY

# 1. Start ComfyUI on port 8188
COMFY_PID_FILE="${LOGS_DIR}/comfyui.pid"
COMFY_LOG="${LOGS_DIR}/comfyui.log"

if curl -fsS --max-time 2 "${COMFYUI_PROBE_URL}" >/dev/null 2>&1; then
  log "ComfyUI already reachable on ${COMFYUI_PROBE_URL}."
elif is_pid_matching "${COMFY_PID_FILE}" "${COMFY_MAIN}"; then
  log "ComfyUI process already running (PID $(cat "${COMFY_PID_FILE}"))."
else
  rm -f "${COMFY_PID_FILE}"
  log "Starting ComfyUI on ${COMFYUI_HOST}:${COMFYUI_PORT}..."
  nohup "${VENV_PY}" "${COMFY_MAIN}" \
    --listen "${COMFYUI_HOST}" \
    --port "${COMFYUI_PORT}" \
    < /dev/null >> "${COMFY_LOG}" 2>&1 &
  echo $! > "${COMFY_PID_FILE}"
  log "ComfyUI started with PID $(cat "${COMFY_PID_FILE}")."
fi

# 2. Wait for ComfyUI readiness before starting Gradio
elapsed=0
until curl -fsS --max-time 2 "${COMFYUI_PROBE_URL}" >/dev/null 2>&1; do
  if ! is_pid_matching "${COMFY_PID_FILE}" "${COMFY_MAIN}"; then
    log "ERROR: ComfyUI process exited before becoming ready. Last log lines:"
    tail -n 40 "${COMFY_LOG}" | tee -a "${START_LOG}" >&2 || true
    exit 1
  fi
  if [ "${elapsed}" -ge "${COMFYUI_READY_TIMEOUT}" ]; then
    log "ERROR: ComfyUI did not become ready within ${COMFYUI_READY_TIMEOUT}s. Last log lines:"
    tail -n 40 "${COMFY_LOG}" | tee -a "${START_LOG}" >&2 || true
    exit 1
  fi
  sleep 2
  elapsed=$((elapsed + 2))
done
log "ComfyUI is ready (${COMFYUI_PROBE_URL}, waited ${elapsed}s)."

# 3. Start Gradio WebUI on port 7860
WEBUI_PID_FILE="${LOGS_DIR}/webui.pid"
WEBUI_LOG="${LOGS_DIR}/webui.log"
GRADIO_PROBE_URL="http://127.0.0.1:${GRADIO_PORT}/"

if curl -fsS --max-time 2 "${GRADIO_PROBE_URL}" >/dev/null 2>&1; then
  log "Gradio WebUI already reachable on ${GRADIO_PROBE_URL}."
elif is_pid_matching "${WEBUI_PID_FILE}" "${WEBUI_APP}"; then
  log "Gradio WebUI already running (PID $(cat "${WEBUI_PID_FILE}"))."
else
  rm -f "${WEBUI_PID_FILE}"
  log "Starting Gradio WebUI on ${GRADIO_HOST}:${GRADIO_PORT}..."
  nohup "${VENV_PY}" "${WEBUI_APP}" < /dev/null >> "${WEBUI_LOG}" 2>&1 &
  echo $! > "${WEBUI_PID_FILE}"
  log "Gradio WebUI started with PID $(cat "${WEBUI_PID_FILE}")."
fi

#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_DIR="/workspace"
LOGS_DIR="${WORKSPACE_DIR}/logs"
VENV_PY="${WORKSPACE_DIR}/venv/bin/python"
COMFY_MAIN="${WORKSPACE_DIR}/ComfyUI/main.py"
WEBUI_APP="${WORKSPACE_DIR}/webui/app.py"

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

mkdir -p "${LOGS_DIR}" \
  "${WORKSPACE_DIR}/.cache/huggingface" \
  "${WORKSPACE_DIR}/.cache/torch" \
  "${WORKSPACE_DIR}/.cache/gradio"

START_LOG="${LOGS_DIR}/start.log"
log() {
  printf '[%s] %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*" | tee -a "${START_LOG}"
}

if [ ! -x "${VENV_PY}" ] || [ ! -f "${COMFY_MAIN}" ] || [ ! -f "${WEBUI_APP}" ]; then
  log "Workspace not yet bootstrapped (missing venv, ComfyUI/main.py, or webui/app.py). Skipping autostart."
  exit 0
fi

export PATH="${WORKSPACE_DIR}/bin:${WORKSPACE_DIR}/venv/bin:${PATH}"
export HF_HOME="${WORKSPACE_DIR}/.cache/huggingface"
export HF_HUB_DISABLE_TELEMETRY=1
export TORCH_HOME="${WORKSPACE_DIR}/.cache/torch"
export GRADIO_TEMP_DIR="${WORKSPACE_DIR}/.cache/gradio"
export COMFYUI_URL="http://127.0.0.1:${COMFYUI_PORT}"
export LORAS_DIR="${WORKSPACE_DIR}/ComfyUI/models/loras"
export QWEN_WORKFLOW_PATH="${QWEN_WORKFLOW_PATH:-${WORKSPACE_DIR}/workflows/qwen_21_edit_api.json}"
export QWEN_INPAINT_WORKFLOW_PATH="${QWEN_INPAINT_WORKFLOW_PATH:-${WORKSPACE_DIR}/workflows/qwen_21_contour_inpaint_api.json}"
export WAN_WORKFLOW_PATH="${WAN_WORKFLOW_PATH:-${WORKSPACE_DIR}/workflows/wan22_i2v_api.json}"
export WORKFLOW_PATH="${WORKFLOW_PATH:-${WORKSPACE_DIR}/workflows/qwen_21_edit_api.json}"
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

# 4. Fallback: ensure JupyterLab is running on port 8888 if JUPYTER_PASSWORD is set
JUPYTER_PID_FILE="${LOGS_DIR}/jupyter.pid"
JUPYTER_LOG="${LOGS_DIR}/jupyter.log"

if curl -s -o /dev/null --max-time 2 "http://127.0.0.1:8888/login" >/dev/null 2>&1; then
  log "JupyterLab already running on port 8888."
elif is_pid_matching "${JUPYTER_PID_FILE}" "jupyter"; then
  log "JupyterLab process already running (PID $(cat "${JUPYTER_PID_FILE}"))."
elif command -v jupyter >/dev/null 2>&1 && [ -n "${JUPYTER_PASSWORD:-}" ]; then
  log "Starting JupyterLab fallback on 0.0.0.0:8888..."
  nohup jupyter lab \
    --allow-root \
    --no-browser \
    --port=8888 \
    --ip=0.0.0.0 \
    --FileContentsManager.delete_to_trash=False \
    --ServerApp.terminado_settings='{"shell_command":["/bin/bash"]}' \
    --ServerApp.token="${JUPYTER_PASSWORD}" \
    --ServerApp.allow_origin='*' \
    --ServerApp.preferred_dir=/workspace \
    < /dev/null >> "${JUPYTER_LOG}" 2>&1 &
  echo $! > "${JUPYTER_PID_FILE}"
  log "JupyterLab started with PID $(cat "${JUPYTER_PID_FILE}")."
fi

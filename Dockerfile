FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

ENV PYTHONUNBUFFERED=1 \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_PREFERENCE=only-managed \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_XET_HIGH_PERFORMANCE=1 \
    PATH="/opt/uv:/opt/venv/bin:${PATH}"

# Layer 1: uv + standalone Python 3.11 + virtual environment under /opt (outside /workspace)
RUN mkdir -p /opt/uv /opt/python /opt/app/webui /opt/app/workflows && \
    curl -fL --retry 3 --retry-delay 3 "https://astral.sh/uv/install.sh" -o /tmp/uv-install.sh.part && \
    mv -f /tmp/uv-install.sh.part /tmp/uv-install.sh && \
    UV_UNMANAGED_INSTALL=/opt/uv sh /tmp/uv-install.sh && \
    rm -f /tmp/uv-install.sh && \
    /opt/uv/uv python install 3.11 && \
    /opt/uv/uv venv --python 3.11 /opt/venv

# Layer 2: PyTorch CUDA 12.8 + Gradio WebUI & HF transfer dependencies
RUN /opt/uv/uv pip install --no-cache --python /opt/venv/bin/python \
      torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 \
      --index-url https://download.pytorch.org/whl/cu128 && \
    /opt/uv/uv pip install --no-cache --python /opt/venv/bin/python \
      "gradio>=5.0.0" "requests>=2.32.0" "pillow>=10.0.0" "huggingface_hub>=0.30.0" "hf_xet" \
      "opencv-python-headless>=4.10.0" "onnx>=1.16.0" "onnxruntime-gpu>=1.21.0,<1.27.0"

# Layer 3: ComfyUI + custom nodes + requirements
ARG COMFYUI_CACHE_BUST=2026-12-17-h3
RUN echo "ComfyUI cache bust ${COMFYUI_CACHE_BUST}" && \
    git clone --depth 1 "https://github.com/comfyanonymous/ComfyUI.git" /opt/ComfyUI && \
    /opt/uv/uv pip install --no-cache --python /opt/venv/bin/python -r /opt/ComfyUI/requirements.txt && \
    git clone --depth 1 "https://github.com/Comfy-Org/ComfyUI-Manager.git" /opt/ComfyUI/custom_nodes/ComfyUI-Manager && \
    /opt/uv/uv pip install --no-cache --python /opt/venv/bin/python -r /opt/ComfyUI/custom_nodes/ComfyUI-Manager/requirements.txt && \
    git clone --depth 1 "https://github.com/rgthree/rgthree-comfy.git" /opt/ComfyUI/custom_nodes/rgthree-comfy && \
    if [ -s /opt/ComfyUI/custom_nodes/rgthree-comfy/requirements.txt ]; then \
      /opt/uv/uv pip install --no-cache --python /opt/venv/bin/python -r /opt/ComfyUI/custom_nodes/rgthree-comfy/requirements.txt; \
    fi && \
    git clone --depth 1 "https://github.com/kijai/ComfyUI-Florence2.git" /opt/ComfyUI/custom_nodes/ComfyUI-Florence2 && \
    if [ -s /opt/ComfyUI/custom_nodes/ComfyUI-Florence2/requirements.txt ]; then \
      /opt/uv/uv pip install --no-cache --python /opt/venv/bin/python -r /opt/ComfyUI/custom_nodes/ComfyUI-Florence2/requirements.txt; \
    fi && \
    git clone --depth 1 "https://github.com/kijai/ComfyUI-segment-anything-2.git" /opt/ComfyUI/custom_nodes/ComfyUI-segment-anything-2 && \
    if [ -s /opt/ComfyUI/custom_nodes/ComfyUI-segment-anything-2/requirements.txt ]; then \
      /opt/uv/uv pip install --no-cache --python /opt/venv/bin/python -r /opt/ComfyUI/custom_nodes/ComfyUI-segment-anything-2/requirements.txt; \
    fi

# Layer 4: Application code, validated workflows, and boot scripts
COPY webui/app.py /opt/app/webui/app.py
COPY webui/face_fix.py /opt/app/webui/face_fix.py
COPY workflows/qwen_21_edit_api.json /opt/app/workflows/qwen_21_edit_api.json
COPY docker/download_models.py /opt/app/download_models.py
COPY docker/boot.sh /opt/app/boot.sh
COPY docker/entrypoint.sh /opt/app/entrypoint.sh

RUN chmod +x /opt/app/boot.sh /opt/app/entrypoint.sh

EXPOSE 7860 8188 8888 22

CMD ["/opt/app/entrypoint.sh"]

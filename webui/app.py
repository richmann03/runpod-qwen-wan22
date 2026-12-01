"""Gradio WebUI for Qwen-Image-2.1 (Image Edit/T2I) and Wan 2.2 I2V 14B (Image-to-Video) via ComfyUI API."""

from __future__ import annotations

import copy
import json
import math
import os
import random
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from typing import Any

import gradio as gr
import requests
from PIL import Image, ImageChops

COMFYUI_URL = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188").rstrip("/")
LORAS_DIR = Path(os.environ.get("LORAS_DIR", "/workspace/ComfyUI/models/loras"))
DIFFUSION_MODELS_DIR = Path(
    os.environ.get(
        "DIFFUSION_MODELS_DIR", "/workspace/ComfyUI/models/diffusion_models"
    )
)
QWEN_WORKFLOW_PATH = Path(
    os.environ.get(
        "QWEN_WORKFLOW_PATH", "/workspace/workflows/qwen_21_edit_api.json"
    )
)
QWEN_INPAINT_WORKFLOW_PATH = Path(
    os.environ.get(
        "QWEN_INPAINT_WORKFLOW_PATH",
        "/workspace/workflows/qwen_21_contour_inpaint_api.json",
    )
)
WAN_WORKFLOW_PATH = Path(
    os.environ.get(
        "WAN_WORKFLOW_PATH", "/workspace/workflows/wan22_i2v_api.json"
    )
)
GRADIO_TEMP_DIR = Path(
    os.environ.get("GRADIO_TEMP_DIR", tempfile.gettempdir())
)
GRADIO_HOST = os.environ.get("GRADIO_HOST", "0.0.0.0")
GRADIO_PORT = int(os.environ.get("GRADIO_PORT", "7860"))
GENERATION_TIMEOUT_S = float(os.environ.get("GENERATION_TIMEOUT_S", "1200"))

MODEL_QWEN = "Qwen-Image-2.1 (Bild-Edit / T2I)"
MODEL_WAN = "Wan 2.2 I2V 14B (Bild → Video)"
MODEL_QWEN_INPAINT = "Qwen-Image-2.1 (Kontur- & Falten-Inpaint)"

LORA_EXTENSIONS = {".safetensors", ".pt", ".ckpt"}
MAX_GENERATIONS = 8

# --- Qwen-Image-2.1 constants ---
QWEN_UNET_BF16 = "qwen_image_2.1_bf16.safetensors"
QWEN_UNET_INT8 = "qwen_image_2.1_int8_convrot.safetensors"
QWEN_DEFAULT_LORA = "chatrlabs-omni-lora-v0.1-bf16.safetensors"
QWEN_TURBO_LORA = "chatrlabs-omni-turbo-8step-fp32.safetensors"
QWEN_DEFAULT_STEPS = 35
QWEN_DEFAULT_CFG = 3.5
QWEN_DEFAULT_CFG_NORM = 1.0
QWEN_DEFAULT_RESOLUTION = 0
QWEN_DEFAULT_SAMPLER = "res_multistep"
QWEN_DEFAULT_SCHEDULER = "beta"
QWEN_SAMPLER_CHOICES = [
    "res_multistep",
    "euler",
    "dpmpp_2m",
    "dpmpp_2m_sde",
    "er_sde",
    "heun",
]
QWEN_SCHEDULER_CHOICES = [
    "beta",
    "simple",
    "sgm_uniform",
    "karras",
    "normal",
]
QWEN_REALISM_POS_SUFFIX = (
    "unretouched raw photograph, natural skin pores, subtle skin imperfections, "
    "matte skin texture, fine natural film grain, matching original camera noise and lighting"
)
QWEN_REALISM_NEG_DEFAULT = (
    "plastic skin, waxy skin, airbrushed, overly smooth skin, glossy skin, "
    "cgi, 3d render, doll, beauty filter, retouched, oversaturated"
)

QWEN_NODE_LOAD_IMAGE = "1"
QWEN_NODE_UNET_LOADER = "2"
QWEN_NODE_CLIP_LOADER = "3"
QWEN_NODE_VAE_LOADER = "4"
QWEN_NODE_LORA_LOADER = "5"
QWEN_NODE_CACHE = "6"
QWEN_NODE_TEXT_ENCODE = "7"
QWEN_NODE_KSAMPLER = "8"
QWEN_NODE_VAE_DECODE = "9"
QWEN_NODE_SAVE_IMAGE = "10"
QWEN_NODE_LOAD_REF_IMAGE = "11"
QWEN_NODE_CFG_NORM = "12"

QWEN_REQUIRED_NODE_IDS = (
    QWEN_NODE_LOAD_IMAGE,
    QWEN_NODE_UNET_LOADER,
    QWEN_NODE_CLIP_LOADER,
    QWEN_NODE_VAE_LOADER,
    QWEN_NODE_LORA_LOADER,
    QWEN_NODE_CACHE,
    QWEN_NODE_TEXT_ENCODE,
    QWEN_NODE_KSAMPLER,
    QWEN_NODE_VAE_DECODE,
    QWEN_NODE_SAVE_IMAGE,
)

# --- Qwen-Image-2.1 Contour & Fold Inpaint constants ---
QWEN_INPAINT_DEFAULT_DENOISE = 0.45
QWEN_INPAINT_DEFAULT_MASK_BLUR = 18
QWEN_INPAINT_DEFAULT_MASK_GROW = 6
QWEN_INPAINT_DEFAULT_GRAIN = 0.0
QWEN_INPAINT_PRESET_CLOTHES = "clothes"
QWEN_INPAINT_PRESET_ANATOMY = "anatomy"
QWEN_INPAINT_PRESET_SHEER = "sheer"
QWEN_INPAINT_PRESET_SHEER_PASS2 = "sheer_pass2"
QWEN_INPAINT_SHEER_PROMPT_DEFAULT = (
    "thin semi-transparent sheer fabric clinging closely to the body, "
    "following the exact underlying pose with fine tension creases and realistic compression folds, "
    "subtle silhouette and darker outline of underwear, straps, and natural body contours softly showing through the translucent cloth, "
    "preserving original fold geometry and shadows, fine realistic textile weave, "
    "soft natural lighting slightly passing through the fabric, matching original skin tone and lighting"
)
QWEN_INPAINT_SHEER_PASS2_PROMPT_DEFAULT = (
    "refine existing sheer translucent fabric weave and fine tension creases, "
    "enhancing subtle natural backlighting and soft visibility of underlying underwear edges and body contours through the thin cloth, "
    "preserving exact fold geometry, pose, shadows, and natural skin tone without ghosting"
)
QWEN_INPAINT_SHEER_NEG_DEFAULT = (
    f"{QWEN_REALISM_NEG_DEFAULT}, "
    "opaque thick fabric, flat texture, bodypaint, painted-on details, harsh drawn outlines, double seam ghosting"
)

QWEN_INPAINT_NODE_SCALE_WORK = "13"
QWEN_INPAINT_NODE_VAE_ENCODE = "14"
QWEN_INPAINT_NODE_SCALE_OUT = "15"
QWEN_INPAINT_NODE_LOAD_MASK = "16"
QWEN_INPAINT_NODE_IMAGE_TO_MASK = "17"
QWEN_INPAINT_NODE_GROW_MASK = "18"
QWEN_INPAINT_NODE_MASK_TO_IMAGE = "19"
QWEN_INPAINT_NODE_MASK_BLUR = "20"
QWEN_INPAINT_NODE_BLUR_TO_MASK = "21"
QWEN_INPAINT_NODE_COMPOSITE = "22"
QWEN_INPAINT_NODE_GRAIN = "23"

QWEN_INPAINT_REQUIRED_NODE_IDS = (
    *QWEN_REQUIRED_NODE_IDS,
    QWEN_INPAINT_NODE_SCALE_WORK,
    QWEN_INPAINT_NODE_VAE_ENCODE,
    QWEN_INPAINT_NODE_SCALE_OUT,
    QWEN_INPAINT_NODE_LOAD_MASK,
    QWEN_INPAINT_NODE_IMAGE_TO_MASK,
    QWEN_INPAINT_NODE_GROW_MASK,
    QWEN_INPAINT_NODE_MASK_TO_IMAGE,
    QWEN_INPAINT_NODE_MASK_BLUR,
    QWEN_INPAINT_NODE_BLUR_TO_MASK,
    QWEN_INPAINT_NODE_COMPOSITE,
    QWEN_INPAINT_NODE_GRAIN,
)

# --- Wan 2.2 I2V 14B constants ---
WAN_MODE_LIGHTNING = "Lightning 4-Step (schnell, ~60–90 s, CFG 1.0)"
WAN_MODE_QUALITY = "Qualität 20-Step (ohne Lightning-LoRA, CFG 3.5, ~6–8 Min)"
WAN_LORA_LIGHTNING_HIGH = "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors"
WAN_LORA_LIGHTNING_LOW = "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors"
WAN_DEFAULT_LIGHTNING_LOW_STRENGTH = 0.6
WAN_FPS = 16
WAN_DEFAULT_SHIFT = 5.0
WAN_PREFIX = "wan22/"
WAN_HIGH_PREFIX = "wan22/high/"
WAN_LOW_PREFIX = "wan22/low/"

WAN_LORA_ANATOMY_HIGH = "wan22/high/DR34ML4Y_I2V_14B_HIGH_V2.safetensors"
WAN_LORA_ANATOMY_LOW = "wan22/low/DR34ML4Y_I2V_14B_LOW_V2.safetensors"
WAN_LORA_PHYSICS_HIGH = "wan22/high/BounceHighWan2_2.safetensors"
WAN_LORA_DETAIL_LOW = "wan22/low/Wan2.2-I2V-Low-MysticXXX.safetensors"
WAN_LORA_SKIN_LOW = "wan22/low/W25_Realistic_I2V_LOW_v2.safetensors"

WAN_LORA_METADATA: dict[str, dict[str, Any]] = {
    WAN_LORA_ANATOMY_HIGH: {
        "role": "Anatomie-Allrounder (HIGH)",
        "triggers": ["m15510n4ry", "bl0wj0b", "c0wg1rl", "d0gg1e", "d0ubl3_bj"],
    },
    WAN_LORA_ANATOMY_LOW: {
        "role": "Anatomie-Allrounder (LOW)",
        "triggers": ["m15510n4ry", "bl0wj0b", "d0gg1e", "c0wg1rl", "d0ubl3_bj"],
    },
    WAN_LORA_PHYSICS_HIGH: {
        "role": "Körperphysik / Bewegung (HIGH)",
        "triggers": ["her breasts are bouncing"],
    },
    WAN_LORA_DETAIL_LOW: {
        "role": "Feindetails & NSFW-Schärfe (LOW)",
        "triggers": [],
    },
    WAN_LORA_SKIN_LOW: {
        "role": "Hauttextur & Realismus (LOW)",
        "triggers": [],
    },
}

WAN_PRESET_PUR = "Pur (keine Extra-LoRAs)"
WAN_PRESET_REALISM = "Realismus & Anatomie (Empfohlen)"
WAN_PRESET_PHYSICS = "Anatomie + Physik"
WAN_PRESET_CHOICES = [
    WAN_PRESET_PUR,
    WAN_PRESET_REALISM,
    WAN_PRESET_PHYSICS,
]
WAN_PRESETS: dict[str, dict[str, Any]] = {
    WAN_PRESET_PUR: {
        "high": [("None", 0.0), ("None", 0.0), ("None", 0.0)],
        "low": [("None", 0.0), ("None", 0.0), ("None", 0.0)],
        "lightning_low_strength": 0.6,
    },
    WAN_PRESET_REALISM: {
        "high": [(WAN_LORA_ANATOMY_HIGH, 0.7), ("None", 0.0), ("None", 0.0)],
        "low": [(WAN_LORA_ANATOMY_LOW, 0.5), (WAN_LORA_SKIN_LOW, 0.35), ("None", 0.0)],
        "lightning_low_strength": 0.6,
    },
    WAN_PRESET_PHYSICS: {
        "high": [(WAN_LORA_ANATOMY_HIGH, 0.65), (WAN_LORA_PHYSICS_HIGH, 0.55), ("None", 0.0)],
        "low": [(WAN_LORA_ANATOMY_LOW, 0.5), (WAN_LORA_SKIN_LOW, 0.3), ("None", 0.0)],
        "lightning_low_strength": 0.6,
    },
}

WAN_DEFAULT_NEG = (
    "overexposed, static, blurred details, subtitles, worst quality, low quality, "
    "JPEG artifacts, ugly, deformed hands, fused fingers, motionless picture, "
    "messy background, distorted anatomy, oversized anatomy, exaggerated proportions, "
    "inflated body parts, disproportionate, plastic skin, waxy"
)
WAN_RES_AUTO_480P = "Auto 480p (schnell, Seitenverhältnis erhalten)"
WAN_RES_AUTO_720P = "Auto 720p (scharf, Seitenverhältnis erhalten)"
WAN_RES_SQUARE = "640 × 640 (Quadrat)"
WAN_RES_PORTRAIT = "480 × 832 (Hochformat 9:16)"
WAN_RES_LANDSCAPE = "832 × 480 (Querformat 16:9)"
WAN_RES_CHOICES = [
    WAN_RES_AUTO_480P,
    WAN_RES_AUTO_720P,
    WAN_RES_SQUARE,
    WAN_RES_PORTRAIT,
    WAN_RES_LANDSCAPE,
]

WAN_NODE_LOAD_IMAGE = "1"
WAN_NODE_UNET_HIGH = "2"
WAN_NODE_UNET_LOW = "3"
WAN_NODE_CLIP = "4"
WAN_NODE_VAE = "5"
WAN_NODE_LORA_HIGH = "6"
WAN_NODE_LORA_LOW = "7"
WAN_NODE_SHIFT_HIGH = "8"
WAN_NODE_SHIFT_LOW = "9"
WAN_NODE_POS_PROMPT = "10"
WAN_NODE_NEG_PROMPT = "11"
WAN_NODE_I2V = "12"
WAN_NODE_KSAMPLER_HIGH = "13"
WAN_NODE_KSAMPLER_LOW = "14"
WAN_NODE_VAE_DECODE = "15"
WAN_NODE_CREATE_VIDEO = "16"
WAN_NODE_SAVE_VIDEO = "17"
WAN_NODE_POWER_LORA_HIGH = "18"
WAN_NODE_POWER_LORA_LOW = "19"

WAN_REQUIRED_NODE_IDS = (
    WAN_NODE_LOAD_IMAGE,
    WAN_NODE_UNET_HIGH,
    WAN_NODE_UNET_LOW,
    WAN_NODE_CLIP,
    WAN_NODE_VAE,
    WAN_NODE_LORA_HIGH,
    WAN_NODE_LORA_LOW,
    WAN_NODE_SHIFT_HIGH,
    WAN_NODE_SHIFT_LOW,
    WAN_NODE_POS_PROMPT,
    WAN_NODE_NEG_PROMPT,
    WAN_NODE_I2V,
    WAN_NODE_KSAMPLER_HIGH,
    WAN_NODE_KSAMPLER_LOW,
    WAN_NODE_VAE_DECODE,
    WAN_NODE_CREATE_VIDEO,
    WAN_NODE_SAVE_VIDEO,
    WAN_NODE_POWER_LORA_HIGH,
    WAN_NODE_POWER_LORA_LOW,
)

_CANCEL_LOCK = threading.Lock()
_CANCEL_EVENTS: dict[str, threading.Event] = {}
_BACKEND_LOCK = threading.Lock()
_LAST_ACTIVE_BACKEND: str | None = None


def _get_cancel_event(session_id: str | None) -> threading.Event:
    """Return or create the cancellation event for a Gradio browser session."""
    key = session_id or "default"
    with _CANCEL_LOCK:
        event = _CANCEL_EVENTS.get(key)
        if event is None:
            event = threading.Event()
            _CANCEL_EVENTS[key] = event
        return event


def request_cancel(session_id: str | None) -> str:
    """Signal a running generation series to stop cleanly after the current job."""
    event = _get_cancel_event(session_id)
    event.set()
    return "Abbruch angefordert – laufende Serie stoppt sauber nach dem aktuellen Job..."


def free_comfyui_vram(comfyui_url: str = COMFYUI_URL) -> tuple[bool, str]:
    """Unload models and free VRAM in ComfyUI via POST /free."""
    global _LAST_ACTIVE_BACKEND
    try:
        resp = requests.post(
            f"{comfyui_url}/free",
            json={"unload_models": True, "free_memory": True},
            timeout=15,
        )
        resp.raise_for_status()
        with _BACKEND_LOCK:
            _LAST_ACTIVE_BACKEND = None
        return True, "ComfyUI-VRAM erfolgreich geleert (/free)."
    except requests.RequestException as exc:
        return False, f"Warnung: ComfyUI /free fehlgeschlagen ({exc})."


def on_manual_free_vram(comfyui_url: str = COMFYUI_URL) -> str:
    """Trigger ComfyUI /free manually and report live free VRAM/RAM from /system_stats."""
    ok, free_msg = free_comfyui_vram(comfyui_url)
    if not ok:
        return free_msg
    try:
        resp = requests.get(f"{comfyui_url}/system_stats", timeout=10)
        resp.raise_for_status()
        stats = resp.json()
        devices = stats.get("devices") or []
        sys_info = stats.get("system") or {}
        parts = [free_msg]
        if devices:
            dev = devices[0]
            vram_free_gb = float(dev.get("vram_free", 0)) / (1024**3)
            vram_total_gb = float(dev.get("vram_total", 0)) / (1024**3)
            if vram_total_gb > 0:
                parts.append(f"GPU VRAM frei: {vram_free_gb:.1f} / {vram_total_gb:.1f} GB")
        ram_free_gb = float(sys_info.get("ram_free", 0)) / (1024**3)
        ram_total_gb = float(sys_info.get("ram_total", 0)) / (1024**3)
        if ram_total_gb > 0:
            parts.append(f"System-RAM frei: {ram_free_gb:.1f} / {ram_total_gb:.1f} GB")
        return "\n".join(parts)
    except (requests.RequestException, ValueError, TypeError):
        return free_msg


def _ensure_backend_vram_ready(backend_name: str) -> None:
    """Unload previous pipeline from VRAM if switching model backends."""
    global _LAST_ACTIVE_BACKEND
    need_free = False
    with _BACKEND_LOCK:
        if _LAST_ACTIVE_BACKEND is not None and _LAST_ACTIVE_BACKEND != backend_name:
            need_free = True
    if need_free:
        free_comfyui_vram()
    with _BACKEND_LOCK:
        _LAST_ACTIVE_BACKEND = backend_name


def _model_family(model_choice: str) -> str:
    """Map UI profile selection to its underlying ComfyUI model family ('qwen' or 'wan')."""
    return "wan" if model_choice == MODEL_WAN else "qwen"


def on_model_change(
    selected_model: str, prev_model: str | None = None
) -> tuple[Any, Any, Any, Any, Any, Any, str, str]:
    """Switch visible UI panels across Qwen Edit, Qwen Contour Inpaint, and Wan 2.2 I2V with smart VRAM free."""
    is_qwen_edit = selected_model == MODEL_QWEN
    is_qwen_inpaint = selected_model == MODEL_QWEN_INPAINT
    is_wan = selected_model == MODEL_WAN

    prev_family = _model_family(prev_model or MODEL_QWEN)
    next_family = _model_family(selected_model)

    if prev_family != next_family:
        ok, free_msg = free_comfyui_vram()
        prefix = "Modell gewechselt" if ok else "Modell gewechselt (VRAM-Unload Warnung)"
        status = f"{prefix}: {selected_model}\n{free_msg}"
    else:
        status = (
            f"Profil gewechselt: {selected_model}\n"
            "Qwen-Image-2.1 bleibt im GPU-VRAM geladen (kein /free zwischen den beiden Qwen-Profilen)."
        )

    return (
        gr.update(visible=is_qwen_edit),
        gr.update(visible=is_wan),
        gr.update(visible=is_qwen_inpaint),
        gr.update(visible=not is_wan),
        gr.update(visible=not is_wan),
        gr.update(visible=is_wan),
        selected_model,
        status,
    )


def send_qwen_image_to_wan(
    last_qwen_img: Image.Image | None,
) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any, Any, str]:
    """Transfer the last generated Qwen image to Wan 2.2 I2V start image and switch mode."""
    if last_qwen_img is None:
        return (
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            "Kein Qwen-Bild vorhanden – bitte zuerst ein Bild mit Qwen-Image-2.1 generieren.",
        )
    ok, free_msg = free_comfyui_vram()
    prefix = "Bild übernommen → Wan 2.2 I2V" if ok else "Bild übernommen (VRAM-Warnung)"
    status = f"{prefix}\n{free_msg}\nJetzt Bewegungs-Prompt eingeben und 'Video generieren' klicken."
    return (
        gr.update(value=MODEL_WAN),
        gr.update(value=last_qwen_img.convert("RGB")),
        gr.update(visible=False),
        gr.update(visible=True),
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=True),
        MODEL_WAN,
        status,
    )


def scan_loras(
    loras_dir: Path = LORAS_DIR,
    include_prefix: str | None = None,
    exclude_prefixes: tuple[str, ...] = (),
) -> list[str]:
    """Return available LoRA filenames relative to loras_dir, filtered by prefix and prefixed with 'None'."""
    items: list[str] = ["None"]
    if not loras_dir.is_dir():
        return items
    found: list[str] = []
    for path in sorted(loras_dir.rglob("*")):
        if not (path.is_file() and path.suffix.lower() in LORA_EXTENSIONS):
            continue
        rel = path.relative_to(loras_dir).as_posix()
        if include_prefix and not rel.startswith(include_prefix):
            continue
        if exclude_prefixes and any(rel.startswith(pref) for pref in exclude_prefixes):
            continue
        found.append(rel)
    return items + sorted(found)


def scan_non_wan22_loras(loras_dir: Path = LORAS_DIR) -> list[str]:
    """Return LoRAs for FLUX.1-Fill / Qwen-Image-2.1 with wan22/ completely hidden."""
    return scan_loras(loras_dir, exclude_prefixes=(WAN_PREFIX,))


def scan_wan22_high_loras(loras_dir: Path = LORAS_DIR) -> list[str]:
    """Return Wan 2.2 High-Noise LoRAs strictly filtered to wan22/high/."""
    return scan_loras(loras_dir, include_prefix=WAN_HIGH_PREFIX)


def scan_wan22_low_loras(loras_dir: Path = LORAS_DIR) -> list[str]:
    """Return Wan 2.2 Low-Noise LoRAs strictly filtered to wan22/low/."""
    return scan_loras(loras_dir, include_prefix=WAN_LOW_PREFIX)


def normalize_loras(loras: list[tuple[str, float]]) -> list[tuple[str, float]]:
    """Filter out empty/None LoRA slots and slots with zero strength."""
    return [
        (name, float(strength))
        for name, strength in loras
        if name and name != "None" and float(strength) != 0.0
    ]


def refresh_qwen_loras(
    cur1: str = "None", cur2: str = "None"
) -> tuple[gr.Dropdown, gr.Dropdown]:
    """Refresh Qwen LoRA dropdown choices from disk while hiding wan22/ and preserving valid selections."""
    choices = scan_non_wan22_loras()
    val1 = (
        cur1
        if cur1 in choices
        else (QWEN_DEFAULT_LORA if QWEN_DEFAULT_LORA in choices else "None")
    )
    val2 = cur2 if cur2 in choices else "None"
    return (
        gr.Dropdown(choices=choices, value=val1),
        gr.Dropdown(choices=choices, value=val2),
    )


def refresh_wan_loras(
    h1: str = "None",
    h2: str = "None",
    h3: str = "None",
    l1: str = "None",
    l2: str = "None",
    l3: str = "None",
) -> tuple[gr.Dropdown, gr.Dropdown, gr.Dropdown, gr.Dropdown, gr.Dropdown, gr.Dropdown]:
    """Refresh the 3 High-Noise and 3 Low-Noise Wan 2.2 LoRA dropdowns from disk."""
    high_choices = scan_wan22_high_loras()
    low_choices = scan_wan22_low_loras()
    return (
        gr.Dropdown(choices=high_choices, value=h1 if h1 in high_choices else "None"),
        gr.Dropdown(choices=high_choices, value=h2 if h2 in high_choices else "None"),
        gr.Dropdown(choices=high_choices, value=h3 if h3 in high_choices else "None"),
        gr.Dropdown(choices=low_choices, value=l1 if l1 in low_choices else "None"),
        gr.Dropdown(choices=low_choices, value=l2 if l2 in low_choices else "None"),
        gr.Dropdown(choices=low_choices, value=l3 if l3 in low_choices else "None"),
    )


def format_wan_trigger_info(
    h1: str,
    hs1: float,
    h2: str,
    hs2: float,
    h3: str,
    hs3: float,
    l1: str,
    ls1: float,
    l2: str,
    ls2: float,
    l3: str,
    ls3: float,
) -> str:
    """Format live trigger words and High/Low strength sums for the selected Wan 2.2 LoRAs."""
    high_active = normalize_loras([(h1, hs1), (h2, hs2), (h3, hs3)])
    low_active = normalize_loras([(l1, ls1), (l2, ls2), (l3, ls3)])

    sum_high = sum(s for _, s in high_active)
    sum_low = sum(s for _, s in low_active)
    high_warn = " (über 1.30!)" if sum_high > 1.301 else ""
    low_warn = " (über 1.00!)" if sum_low > 1.001 else ""

    lines = [
        f"**Aktives LoRA-Budget:** High-Summe `{sum_high:.2f}` / `≤ 1.30`{high_warn} | "
        f"Low-Summe `{sum_low:.2f}` / `≤ 1.00`{low_warn}"
    ]

    active_all = high_active + low_active
    if not active_all:
        lines.append("**Triggerwörter:** Keine Extra-LoRAs aktiv (reines Basismodell + Speed-LoRA).")
        return "\n\n".join(lines)

    seen_triggers: set[str] = set()
    trigger_entries: list[str] = []
    no_trigger_names: list[str] = []

    for rel_path, strength in active_all:
        meta = WAN_LORA_METADATA.get(rel_path, {})
        short_name = Path(rel_path).name
        triggers = meta.get("triggers", [])
        if triggers:
            fresh = [t for t in triggers if t not in seen_triggers]
            seen_triggers.update(fresh)
            words = ", ".join(f"`{t}`" for t in triggers)
            trigger_entries.append(f"- **{short_name}** ({strength:.2f}): {words}")
        else:
            no_trigger_names.append(f"`{short_name}` ({strength:.2f})")

    if trigger_entries:
        lines.append("**Triggerwörter (Civitai `trainedWords`):**\n" + "\n".join(trigger_entries))
    else:
        lines.append("**Triggerwörter:** Gewählte LoRAs benötigen keine speziellen Triggerwörter.")

    if no_trigger_names:
        lines.append(
            "**Ohne Pflicht-Trigger aktiv:** " + ", ".join(no_trigger_names)
        )
    return "\n\n".join(lines)


def _resolve_wan_preset_slots(
    preset_name: str,
    high_choices: list[str],
    low_choices: list[str],
) -> tuple[list[tuple[str, float]], list[tuple[str, float]], float]:
    """Resolve preset High/Low slot tuples against LoRA files actually present on disk."""
    cfg = WAN_PRESETS.get(preset_name, WAN_PRESETS[WAN_PRESET_PUR])
    high_slots = [
        (name if name in high_choices else "None", float(strength) if name in high_choices else 0.0)
        for name, strength in cfg["high"]
    ]
    low_slots = [
        (name if name in low_choices else "None", float(strength) if name in low_choices else 0.0)
        for name, strength in cfg["low"]
    ]
    return high_slots, low_slots, float(cfg["lightning_low_strength"])


def apply_wan_preset(
    preset_name: str,
) -> tuple[Any, ...]:
    """Prefill Wan 2.2 High/Low LoRA slots, Low-Speed strength, and Trigger info from a preset."""
    high_choices = scan_wan22_high_loras()
    low_choices = scan_wan22_low_loras()
    high_slots, low_slots, lightning_low = _resolve_wan_preset_slots(
        preset_name, high_choices, low_choices
    )

    trigger_md = format_wan_trigger_info(
        high_slots[0][0],
        high_slots[0][1],
        high_slots[1][0],
        high_slots[1][1],
        high_slots[2][0],
        high_slots[2][1],
        low_slots[0][0],
        low_slots[0][1],
        low_slots[1][0],
        low_slots[1][1],
        low_slots[2][0],
        low_slots[2][1],
    )
    status = (
        f"Wan-2.2-Preset aktiv: {preset_name} | "
        f"Low-Speed-LoRA: {lightning_low:.2f}"
    )
    return (
        gr.Dropdown(choices=high_choices, value=high_slots[0][0]),
        gr.update(value=high_slots[0][1]),
        gr.Dropdown(choices=high_choices, value=high_slots[1][0]),
        gr.update(value=high_slots[1][1]),
        gr.Dropdown(choices=high_choices, value=high_slots[2][0]),
        gr.update(value=high_slots[2][1]),
        gr.Dropdown(choices=low_choices, value=low_slots[0][0]),
        gr.update(value=low_slots[0][1]),
        gr.Dropdown(choices=low_choices, value=low_slots[1][0]),
        gr.update(value=low_slots[1][1]),
        gr.Dropdown(choices=low_choices, value=low_slots[2][0]),
        gr.update(value=low_slots[2][1]),
        gr.update(value=lightning_low),
        gr.update(value=trigger_md),
        status,
    )


def scan_qwen_unets(models_dir: Path = DIFFUSION_MODELS_DIR) -> list[str]:
    """Return available Qwen-Image-2.1 diffusion models, preferring BF16 first."""
    found: list[str] = []
    if models_dir.is_dir():
        found = sorted(
            path.relative_to(models_dir).as_posix()
            for path in models_dir.rglob("*.safetensors")
            if path.is_file() and "qwen" in path.name.lower()
        )
    if not found:
        return [QWEN_UNET_BF16, QWEN_UNET_INT8]
    ordered: list[str] = []
    for preferred in (QWEN_UNET_BF16, QWEN_UNET_INT8):
        if preferred in found:
            ordered.append(preferred)
    for item in found:
        if item not in ordered:
            ordered.append(item)
    return ordered


def on_qwen_unet_change(unet_name: str) -> str:
    """Free ComfyUI VRAM when switching between BF16 and INT8 Qwen UNETs."""
    ok, free_msg = free_comfyui_vram()
    prefix = "Qwen-Modell gewechselt" if ok else "Qwen-Modell gewechselt (VRAM-Warnung)"
    return f"{prefix}: {unet_name}\n{free_msg}"


def compose_qwen_prompt(prompt_text: str, realism_boost: bool) -> str:
    """Append photorealism micro-texture cues when Fotorealismus-Boost is enabled."""
    clean = prompt_text.strip()
    if not realism_boost:
        return clean
    if (
        "natural skin pores" in clean.lower()
        or "unretouched raw photograph" in clean.lower()
    ):
        return clean
    return f"{clean}, {QWEN_REALISM_POS_SUFFIX}"


def apply_qwen_preset(
    preset: str,
) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any, Any, Any, Any, Any, str]:
    """Apply Turbo (8-step CFG 1.0) or Max-Quality (35-step CFG 3.5 + CFGNorm) preset."""
    choices = scan_non_wan22_loras()
    omni = QWEN_DEFAULT_LORA if QWEN_DEFAULT_LORA in choices else "None"
    turbo = QWEN_TURBO_LORA if QWEN_TURBO_LORA in choices else "None"

    if preset == "turbo":
        status = (
            "Preset aktiv: Turbo Realismus (8 Steps, CFG 1.0, Omni LoRA 1.0 + 8-Step Turbo LoRA 1.0, "
            "Sampler euler / simple, Fotorealismus-Boost an, Originalgröße)."
        )
        return (
            gr.Dropdown(choices=choices, value=omni),
            gr.update(value=1.0),
            gr.Dropdown(choices=choices, value=turbo),
            gr.update(value=1.0),
            gr.update(value=8),
            gr.update(value=1.0),
            gr.update(value="euler"),
            gr.update(value="simple"),
            gr.update(value=1.0),
            gr.update(value=True),
            gr.update(value=QWEN_REALISM_NEG_DEFAULT),
            gr.update(value=0),
            status,
        )

    status = (
        "Preset aktiv: Max-Qualität (35 Steps, CFG 3.5 + CFGNorm 1.0, Omni LoRA 0.80, "
        "Sampler res_multistep / beta, Fotorealismus-Boost an, Originalgröße)."
    )
    return (
        gr.Dropdown(choices=choices, value=omni),
        gr.update(value=0.80),
        gr.Dropdown(choices=choices, value="None"),
        gr.update(value=1.0),
        gr.update(value=35),
        gr.update(value=3.5),
        gr.update(value="res_multistep"),
        gr.update(value="beta"),
        gr.update(value=1.0),
        gr.update(value=True),
        gr.update(value=QWEN_REALISM_NEG_DEFAULT),
        gr.update(value=0),
        status,
    )


def apply_qwen_inpaint_preset(
    preset: str,
) -> tuple[Any, ...]:
    """Apply Clothes, Anatomy/Skin, Sheer, or Sheer Pass 2 preset for Qwen Contour Inpaint."""
    choices = scan_non_wan22_loras()
    omni = QWEN_DEFAULT_LORA if QWEN_DEFAULT_LORA in choices else "None"
    omni_strength = 0.75 if omni != "None" else 0.0

    if preset == QWEN_INPAINT_PRESET_SHEER:
        denoise, blur, grow, grain = 0.55, 20, 8, 0.02
        lora_val, lora_strength = omni, omni_strength
        prompt_update = gr.update(value=QWEN_INPAINT_SHEER_PROMPT_DEFAULT)
        neg_prompt_update = gr.update(value=QWEN_INPAINT_SHEER_NEG_DEFAULT)
        status = (
            f"Kontur-Inpaint-Preset aktiv: Durchscheinend (Falten, Unterwäsche & Konturen) | "
            f"Denoise: 0.55 | Mask Blur: 20 px | Mask Grow: 8 px | "
            f"LoRA 1: {lora_val} ({lora_strength:.2f}) | Haut-Korn: 0.02 | "
            f"35 Steps, CFG 3.5 + CFGNorm 1.0 | Prompt & Negativ-Prompt vorbelegt "
            f"(für Pass 2 danach 'Durchscheinend Pass 2' nutzen)."
        )
    elif preset == QWEN_INPAINT_PRESET_SHEER_PASS2:
        denoise, blur, grow, grain = 0.40, 20, 8, 0.02
        lora_val, lora_strength = omni, omni_strength
        prompt_update = gr.update(value=QWEN_INPAINT_SHEER_PASS2_PROMPT_DEFAULT)
        neg_prompt_update = gr.update(value=QWEN_INPAINT_SHEER_NEG_DEFAULT)
        status = (
            f"Kontur-Inpaint-Preset aktiv: Durchscheinend Pass 2 (Feinschliff) | "
            f"Denoise: 0.40 | Mask Blur: 20 px | Mask Grow: 8 px | "
            f"LoRA 1: {lora_val} ({lora_strength:.2f}) | Haut-Korn: 0.02 | "
            f"35 Steps, CFG 3.5 + CFGNorm 1.0 | Pass-2-Prompt & Negativ-Prompt vorbelegt."
        )
    elif preset == QWEN_INPAINT_PRESET_ANATOMY:
        denoise, blur, grow, grain = 0.85, 22, 10, 0.03
        lora_val, lora_strength = omni, omni_strength
        prompt_update = gr.update()
        neg_prompt_update = gr.update(value=QWEN_REALISM_NEG_DEFAULT)
        status = (
            f"Kontur-Inpaint-Preset aktiv: Anatomie / Haut (ohne Ghosting) | "
            f"Denoise: 0.85 | Mask Blur: 22 px | Mask Grow: 10 px | "
            f"LoRA 1: {lora_val} ({lora_strength:.2f}) | Haut-Korn: 0.03"
        )
    else:
        denoise, blur, grow, grain = 0.45, 18, 6, 0.0
        lora_val, lora_strength = "None", 0.0
        prompt_update = gr.update()
        neg_prompt_update = gr.update(value=QWEN_REALISM_NEG_DEFAULT)
        status = (
            "Kontur-Inpaint-Preset aktiv: Kleidung (Falten & Konturen) | "
            "Denoise: 0.45 | Mask Blur: 18 px | Mask Grow: 6 px | "
            "LoRA 1: None (0.00) | Haut-Korn: 0.00"
        )

    return (
        gr.update(value=denoise),
        gr.update(value=blur),
        gr.update(value=grow),
        gr.Dropdown(choices=choices, value=lora_val),
        gr.update(value=lora_strength),
        gr.Dropdown(choices=choices, value="None"),
        gr.update(value=1.0),
        gr.update(value=grain),
        gr.update(value=QWEN_DEFAULT_STEPS),
        gr.update(value=QWEN_DEFAULT_CFG),
        gr.update(value=QWEN_DEFAULT_SAMPLER),
        gr.update(value=QWEN_DEFAULT_SCHEDULER),
        gr.update(value=QWEN_DEFAULT_CFG_NORM),
        gr.update(value=True),
        gr.update(value=QWEN_DEFAULT_RESOLUTION),
        prompt_update,
        neg_prompt_update,
        status,
    )


def compute_wan_dimensions(
    image: Image.Image, resolution_preset: str
) -> tuple[int, int]:
    """Compute Wan 2.2 I2V (width, height) divisible by 16 while preserving aspect ratio."""
    if resolution_preset == WAN_RES_SQUARE:
        return 640, 640
    if resolution_preset == WAN_RES_PORTRAIT:
        return 480, 832
    if resolution_preset == WAN_RES_LANDSCAPE:
        return 832, 480

    target_area = 1280 * 720 if resolution_preset == WAN_RES_AUTO_720P else 832 * 480
    src_w, src_h = image.size
    ratio = max(0.25, min(4.0, src_w / max(1, src_h)))
    raw_w = math.sqrt(target_area * ratio)
    raw_h = math.sqrt(target_area / ratio)
    width = max(256, min(1280, round(raw_w / 16) * 16))
    height = max(256, min(1280, round(raw_h / 16) * 16))
    return int(width), int(height)


def compute_wan_frame_count(duration_s: float, fps: int = WAN_FPS) -> int:
    """Convert video duration in seconds to a valid Wan length (4*k + 1)."""
    raw = max(17, int(round(float(duration_s) * fps)) + 1)
    return ((raw - 1 + 2) // 4) * 4 + 1


def _load_workflow_json(
    path: Path, required_ids: tuple[str, ...], label: str
) -> dict[str, Any]:
    """Load and structurally verify a ComfyUI API workflow JSON."""
    if not path.is_file():
        raise FileNotFoundError(
            f"{label}-Workflow-Datei nicht gefunden: {path}\n"
            f"Bitte validierten API-Workflow unter {path} ablegen."
        )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Ungültiges JSON in {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Workflow {path} muss ein JSON-Objekt mit Node-IDs sein.")

    for node_id in required_ids:
        node = data.get(node_id)
        if not isinstance(node, dict) or not node.get("class_type"):
            raise ValueError(
                f"Workflow {path} fehlt erwartete Node-ID '{node_id}' mit 'class_type'."
            )
    return data


def load_qwen_workflow_template(
    path: Path = QWEN_WORKFLOW_PATH,
) -> dict[str, Any]:
    """Load and structurally verify workflows/qwen_21_edit_api.json."""
    return _load_workflow_json(path, QWEN_REQUIRED_NODE_IDS, "Qwen-Image-2.1")


def load_qwen_inpaint_workflow_template(
    path: Path = QWEN_INPAINT_WORKFLOW_PATH,
) -> dict[str, Any]:
    """Load and structurally verify workflows/qwen_21_contour_inpaint_api.json."""
    return _load_workflow_json(
        path, QWEN_INPAINT_REQUIRED_NODE_IDS, "Qwen-Image-2.1 Kontur-Inpaint"
    )


def compute_qwen_work_dimensions(
    orig_w: int, orig_h: int, resolution: int = 0
) -> tuple[int, int]:
    """Compute working (width, height) as multiples of 32 matching TextEncodeQwenImage21."""
    res = max(0, int(resolution or 0))
    if res > 0:
        ratio = max(1, orig_w) / max(1, orig_h)
        width = round(math.sqrt(res * res * ratio) / 32) * 32
        height = round(math.sqrt(res * res / ratio) / 32) * 32
    else:
        width = round(orig_w / 32) * 32
        height = round(orig_h / 32) * 32
    return max(32, int(width)), max(32, int(height))


def load_wan_workflow_template(
    path: Path = WAN_WORKFLOW_PATH,
) -> dict[str, Any]:
    """Load and structurally verify workflows/wan22_i2v_api.json."""
    return _load_workflow_json(path, WAN_REQUIRED_NODE_IDS, "Wan 2.2 I2V")


def fetch_object_info(comfyui_url: str = COMFYUI_URL) -> dict[str, Any]:
    """Fetch live /object_info schema from ComfyUI."""
    try:
        resp = requests.get(f"{comfyui_url}/object_info", timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as exc:
        raise RuntimeError(
            f"ComfyUI unter {comfyui_url} nicht erreichbar (/object_info): {exc}"
        ) from exc
    if not isinstance(data, dict) or not data:
        raise RuntimeError("ComfyUI /object_info lieferte keine gültigen Node-Daten.")
    return data


def _extract_combo_options(spec: Any) -> list[Any] | None:
    """Return allowed dropdown values from an /object_info input spec, or None."""
    if not isinstance(spec, list) or not spec:
        return None
    first = spec[0]
    if isinstance(first, list):
        return first
    if first == "COMBO" and len(spec) >= 2 and isinstance(spec[1], dict):
        options = spec[1].get("options")
        if isinstance(options, list):
            return options
    if first == "COMFY_DYNAMICCOMBO_V3" and len(spec) >= 2 and isinstance(spec[1], dict):
        opts = spec[1].get("options")
        if isinstance(opts, list):
            return [o.get("key") for o in opts if isinstance(o, dict) and "key" in o]
    return None


def validate_workflow_against_object_info(
    prompt_graph: dict[str, Any], object_info: dict[str, Any]
) -> list[str]:
    """Validate node class_types, required inputs (incl. Autogrow/DynamicCombo), and combo values."""
    errors: list[str] = []

    for node_id, node in prompt_graph.items():
        if not isinstance(node, dict):
            errors.append(f"Node '{node_id}': kein Objekt.")
            continue
        class_type = node.get("class_type")
        if not class_type or class_type not in object_info:
            errors.append(
                f"Node '{node_id}': class_type '{class_type}' nicht in /object_info vorhanden."
            )
            continue

        node_schema = object_info[class_type]
        inputs = node.get("inputs", {})
        if not isinstance(inputs, dict):
            errors.append(f"Node '{node_id}' ({class_type}): 'inputs' ist kein Objekt.")
            continue

        input_sections = node_schema.get("input", {})
        required_inputs = input_sections.get("required", {})
        optional_inputs = input_sections.get("optional", {})

        for req_name, req_spec in required_inputs.items():
            if (
                isinstance(req_spec, list)
                and len(req_spec) >= 2
                and req_spec[0] == "COMFY_AUTOGROW_V3"
                and isinstance(req_spec[1], dict)
            ):
                template_cfg = req_spec[1].get("template", {})
                min_required = int(template_cfg.get("min", 0))
                matched = sum(1 for k in inputs if k.startswith(f"{req_name}."))
                if matched < min_required:
                    errors.append(
                        f"Node '{node_id}' ({class_type}): Dynamic-Input '{req_name}' "
                        f"benötigt mind. {min_required} Einträge (gefunden: {matched})."
                    )
                continue
            if req_name not in inputs:
                errors.append(
                    f"Node '{node_id}' ({class_type}): Pflicht-Input '{req_name}' fehlt."
                )

        all_specs = {**optional_inputs, **required_inputs}
        available_loras: list[Any] | None = None
        if class_type == "Power Lora Loader (rgthree)":
            lora_spec = (
                object_info.get("LoraLoaderModelOnly", {})
                .get("input", {})
                .get("required", {})
                .get("lora_name")
            )
            available_loras = _extract_combo_options(lora_spec)

        for input_name, value in inputs.items():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[1], int):
                continue
            if (
                class_type == "Power Lora Loader (rgthree)"
                and input_name.lower().startswith("lora_")
                and isinstance(value, dict)
            ):
                if value.get("on") and float(value.get("strength", 0.0)) != 0.0:
                    lora_name = value.get("lora")
                    if available_loras is not None and lora_name not in available_loras:
                        errors.append(
                            f"Node '{node_id}' ({class_type}).{input_name}: "
                            f"LoRA {lora_name!r} nicht in /object_info vorhanden."
                        )
                continue
            spec = all_specs.get(input_name)
            options = _extract_combo_options(spec)
            if options is not None and value not in options:
                errors.append(
                    f"Node '{node_id}' ({class_type}).{input_name}: "
                    f"Wert {value!r} nicht in /object_info-Optionen ({len(options)} Einträge)."
                )
    return errors


def build_qwen_edit_graph(
    template: dict[str, Any],
    uploaded_image_name: str | None,
    uploaded_ref_image_name: str | None,
    prompt_text: str,
    negative_prompt: str,
    seed: int,
    loras: list[tuple[str, float]],
    unet_name: str = QWEN_UNET_BF16,
    steps: int = QWEN_DEFAULT_STEPS,
    cfg: float = QWEN_DEFAULT_CFG,
    sampler_name: str = QWEN_DEFAULT_SAMPLER,
    scheduler: str = QWEN_DEFAULT_SCHEDULER,
    cfg_norm_strength: float = QWEN_DEFAULT_CFG_NORM,
    resolution: int = QWEN_DEFAULT_RESOLUTION,
    cache_dtype: str = "default",
) -> dict[str, Any]:
    """Build a Qwen-Image-2.1 ComfyUI API graph with BF16/INT8, CFGNorm, and Turbo LoRA support."""
    prompt_graph = copy.deepcopy(template)

    prompt_graph[QWEN_NODE_UNET_LOADER]["inputs"]["unet_name"] = unet_name
    prompt_graph[QWEN_NODE_UNET_LOADER]["inputs"]["weight_dtype"] = "default"

    text_encode_inputs = prompt_graph[QWEN_NODE_TEXT_ENCODE]["inputs"]
    text_encode_inputs.pop("images.image_1", None)
    text_encode_inputs.pop("images.image_2", None)

    if uploaded_image_name:
        prompt_graph[QWEN_NODE_LOAD_IMAGE]["inputs"]["image"] = uploaded_image_name
        text_encode_inputs["images.image_1"] = [QWEN_NODE_LOAD_IMAGE, 0]
    else:
        prompt_graph.pop(QWEN_NODE_LOAD_IMAGE, None)

    if uploaded_ref_image_name:
        prompt_graph[QWEN_NODE_LOAD_REF_IMAGE] = {
            "class_type": "LoadImage",
            "inputs": {"image": uploaded_ref_image_name},
            "_meta": {"title": "Load Reference Image (image_2)"},
        }
        slot_key = "images.image_2" if uploaded_image_name else "images.image_1"
        text_encode_inputs[slot_key] = [QWEN_NODE_LOAD_REF_IMAGE, 0]

    used_cfg = max(1.0, float(cfg))
    neg_clean = negative_prompt if negative_prompt is not None else ""
    if used_cfg > 1.0 and neg_clean == "":
        neg_clean = " "

    text_encode_inputs["prompt"] = prompt_text
    text_encode_inputs["negative_prompt"] = neg_clean
    text_encode_inputs["resolution"] = max(0, int(resolution))

    prompt_graph[QWEN_NODE_CACHE]["inputs"]["device"] = "auto"
    prompt_graph[QWEN_NODE_CACHE]["inputs"]["dtype"] = (
        cache_dtype if cache_dtype in ("default", "int8", "int4") else "default"
    )

    used_cfg_norm = max(0.0, float(cfg_norm_strength))
    if used_cfg > 1.0 and used_cfg_norm > 0.0:
        prompt_graph[QWEN_NODE_CFG_NORM] = {
            "class_type": "CFGNorm",
            "inputs": {
                "model": [QWEN_NODE_CACHE, 0],
                "strength": used_cfg_norm,
                "pre_cfg": False,
            },
            "_meta": {"title": "CFG Norm (True CFG Anti-Plastic)"},
        }
        prompt_graph[QWEN_NODE_KSAMPLER]["inputs"]["model"] = [QWEN_NODE_CFG_NORM, 0]
    else:
        prompt_graph.pop(QWEN_NODE_CFG_NORM, None)
        prompt_graph[QWEN_NODE_KSAMPLER]["inputs"]["model"] = [QWEN_NODE_CACHE, 0]

    prompt_graph[QWEN_NODE_KSAMPLER]["inputs"]["seed"] = int(seed)
    prompt_graph[QWEN_NODE_KSAMPLER]["inputs"]["steps"] = max(1, int(steps))
    prompt_graph[QWEN_NODE_KSAMPLER]["inputs"]["cfg"] = used_cfg
    prompt_graph[QWEN_NODE_KSAMPLER]["inputs"]["sampler_name"] = (
        sampler_name or QWEN_DEFAULT_SAMPLER
    )
    prompt_graph[QWEN_NODE_KSAMPLER]["inputs"]["scheduler"] = (
        scheduler or QWEN_DEFAULT_SCHEDULER
    )

    active_loras = normalize_loras(loras)
    prompt_graph.pop(QWEN_NODE_LORA_LOADER, None)

    model_ref: list[Any] = [QWEN_NODE_UNET_LOADER, 0]
    clip_ref: list[Any] = [QWEN_NODE_CLIP_LOADER, 0]

    for idx, (lora_name, strength) in enumerate(active_loras):
        node_id = QWEN_NODE_LORA_LOADER if idx == 0 else f"5{idx}"
        prompt_graph[node_id] = {
            "class_type": "LoraLoader",
            "inputs": {
                "model": model_ref,
                "clip": clip_ref,
                "lora_name": lora_name,
                "strength_model": float(strength),
                "strength_clip": 0.0,
            },
            "_meta": {"title": f"Qwen LoRA {idx + 1}: {lora_name}"},
        }
        model_ref = [node_id, 0]
        clip_ref = [node_id, 1]

    prompt_graph[QWEN_NODE_CACHE]["inputs"]["model"] = model_ref
    text_encode_inputs["clip"] = clip_ref

    return prompt_graph


def extract_editor_image_and_mask(
    editor_value: Any,
    override_mask: Image.Image | None = None,
) -> tuple[Image.Image, Image.Image]:
    """Extract RGB original image and binary RGB mask (white = inpaint) from gr.ImageEditor."""
    if not isinstance(editor_value, dict) or editor_value.get("background") is None:
        raise ValueError("Bitte zuerst ein Eingabebild im Masken-Editor hochladen.")

    bg_raw = editor_value["background"]
    if not isinstance(bg_raw, Image.Image):
        bg_raw = Image.open(bg_raw)
    orig_rgb = bg_raw.convert("RGB")
    orig_w, orig_h = orig_rgb.size

    if override_mask is not None:
        mask_l = override_mask.convert("L")
        if mask_l.size != (orig_w, orig_h):
            mask_l = mask_l.resize((orig_w, orig_h), Image.Resampling.NEAREST)
        mask_l = mask_l.point(lambda p: 255 if p > 127 else 0)
    else:
        mask_l = Image.new("L", (orig_w, orig_h), 0)
        for layer in editor_value.get("layers") or []:
            if layer is None:
                continue
            layer_img = layer if isinstance(layer, Image.Image) else Image.open(layer)
            layer_rgba = layer_img.convert("RGBA")
            if layer_rgba.size != (orig_w, orig_h):
                layer_rgba = layer_rgba.resize(
                    (orig_w, orig_h), Image.Resampling.NEAREST
                )
            alpha = layer_rgba.getchannel("A").point(lambda p: 255 if p > 0 else 0)
            mask_l = ImageChops.lighter(mask_l, alpha)

        if mask_l.getbbox() is None and editor_value.get("composite") is not None:
            comp_raw = editor_value["composite"]
            comp_img = (
                comp_raw if isinstance(comp_raw, Image.Image) else Image.open(comp_raw)
            )
            comp_rgb = comp_img.convert("RGB")
            if comp_rgb.size != (orig_w, orig_h):
                comp_rgb = comp_rgb.resize((orig_w, orig_h), Image.Resampling.NEAREST)
            diff = ImageChops.difference(orig_rgb, comp_rgb).convert("L")
            mask_l = diff.point(lambda p: 255 if p > 8 else 0)

    if mask_l.getbbox() is None:
        raise ValueError(
            "Keine Maske erkannt – bitte den Kleidungsbereich im Editor mit dem Pinsel übermalen "
            "(oder optional eine fertige Auto-Maske hochladen)."
        )

    return orig_rgb, mask_l.convert("RGB")


def build_qwen_contour_inpaint_graph(
    template: dict[str, Any],
    uploaded_image_name: str,
    uploaded_mask_name: str,
    orig_width: int,
    orig_height: int,
    prompt_text: str,
    negative_prompt: str,
    seed: int,
    loras: list[tuple[str, float]],
    denoise: float = QWEN_INPAINT_DEFAULT_DENOISE,
    mask_blur: int = QWEN_INPAINT_DEFAULT_MASK_BLUR,
    mask_grow: int = QWEN_INPAINT_DEFAULT_MASK_GROW,
    grain_strength: float = QWEN_INPAINT_DEFAULT_GRAIN,
    unet_name: str = QWEN_UNET_BF16,
    steps: int = QWEN_DEFAULT_STEPS,
    cfg: float = QWEN_DEFAULT_CFG,
    sampler_name: str = QWEN_DEFAULT_SAMPLER,
    scheduler: str = QWEN_DEFAULT_SCHEDULER,
    cfg_norm_strength: float = QWEN_DEFAULT_CFG_NORM,
    resolution: int = QWEN_DEFAULT_RESOLUTION,
    cache_dtype: str = "default",
) -> dict[str, Any]:
    """Build a Qwen-Image-2.1 Img2Img + Masked Stitch-Back graph preserving contours and folds."""
    prompt_graph = copy.deepcopy(template)

    prompt_graph[QWEN_NODE_UNET_LOADER]["inputs"]["unet_name"] = unet_name
    prompt_graph[QWEN_NODE_UNET_LOADER]["inputs"]["weight_dtype"] = "default"
    prompt_graph[QWEN_NODE_LOAD_IMAGE]["inputs"]["image"] = uploaded_image_name
    prompt_graph[QWEN_INPAINT_NODE_LOAD_MASK]["inputs"]["image"] = uploaded_mask_name

    work_w, work_h = compute_qwen_work_dimensions(orig_width, orig_height, resolution)
    prompt_graph[QWEN_INPAINT_NODE_SCALE_WORK]["inputs"]["upscale_method"] = "lanczos"
    prompt_graph[QWEN_INPAINT_NODE_SCALE_WORK]["inputs"]["width"] = work_w
    prompt_graph[QWEN_INPAINT_NODE_SCALE_WORK]["inputs"]["height"] = work_h
    prompt_graph[QWEN_INPAINT_NODE_SCALE_WORK]["inputs"]["crop"] = "disabled"

    prompt_graph[QWEN_INPAINT_NODE_SCALE_OUT]["inputs"]["upscale_method"] = "lanczos"
    prompt_graph[QWEN_INPAINT_NODE_SCALE_OUT]["inputs"]["width"] = int(orig_width)
    prompt_graph[QWEN_INPAINT_NODE_SCALE_OUT]["inputs"]["height"] = int(orig_height)
    prompt_graph[QWEN_INPAINT_NODE_SCALE_OUT]["inputs"]["crop"] = "disabled"

    used_cfg = max(1.0, float(cfg))
    neg_clean = negative_prompt if negative_prompt is not None else ""
    if used_cfg > 1.0 and neg_clean == "":
        neg_clean = " "

    text_encode_inputs = prompt_graph[QWEN_NODE_TEXT_ENCODE]["inputs"]
    text_encode_inputs["prompt"] = prompt_text
    text_encode_inputs["negative_prompt"] = neg_clean
    text_encode_inputs["resolution"] = 0
    text_encode_inputs["images.image_1"] = [QWEN_INPAINT_NODE_SCALE_WORK, 0]

    prompt_graph[QWEN_NODE_CACHE]["inputs"]["device"] = "auto"
    prompt_graph[QWEN_NODE_CACHE]["inputs"]["dtype"] = (
        cache_dtype if cache_dtype in ("default", "int8", "int4") else "default"
    )

    used_cfg_norm = max(0.0, float(cfg_norm_strength))
    if used_cfg > 1.0 and used_cfg_norm > 0.0:
        prompt_graph[QWEN_NODE_CFG_NORM] = {
            "class_type": "CFGNorm",
            "inputs": {
                "model": [QWEN_NODE_CACHE, 0],
                "strength": used_cfg_norm,
                "pre_cfg": False,
            },
            "_meta": {"title": "CFG Norm (True CFG Anti-Plastic)"},
        }
        prompt_graph[QWEN_NODE_KSAMPLER]["inputs"]["model"] = [QWEN_NODE_CFG_NORM, 0]
    else:
        prompt_graph.pop(QWEN_NODE_CFG_NORM, None)
        prompt_graph[QWEN_NODE_KSAMPLER]["inputs"]["model"] = [QWEN_NODE_CACHE, 0]

    ks_inputs = prompt_graph[QWEN_NODE_KSAMPLER]["inputs"]
    ks_inputs["seed"] = int(seed)
    ks_inputs["steps"] = max(1, int(steps))
    ks_inputs["cfg"] = used_cfg
    ks_inputs["sampler_name"] = sampler_name or QWEN_DEFAULT_SAMPLER
    ks_inputs["scheduler"] = scheduler or QWEN_DEFAULT_SCHEDULER
    ks_inputs["latent_image"] = [QWEN_INPAINT_NODE_VAE_ENCODE, 0]
    ks_inputs["denoise"] = max(0.05, min(1.0, float(denoise)))

    active_loras = normalize_loras(loras)
    prompt_graph.pop(QWEN_NODE_LORA_LOADER, None)

    model_ref: list[Any] = [QWEN_NODE_UNET_LOADER, 0]
    clip_ref: list[Any] = [QWEN_NODE_CLIP_LOADER, 0]

    for idx, (lora_name, strength) in enumerate(active_loras):
        node_id = QWEN_NODE_LORA_LOADER if idx == 0 else f"5{idx}"
        prompt_graph[node_id] = {
            "class_type": "LoraLoader",
            "inputs": {
                "model": model_ref,
                "clip": clip_ref,
                "lora_name": lora_name,
                "strength_model": float(strength),
                "strength_clip": 0.0,
            },
            "_meta": {"title": f"Qwen LoRA {idx + 1}: {lora_name}"},
        }
        model_ref = [node_id, 0]
        clip_ref = [node_id, 1]

    prompt_graph[QWEN_NODE_CACHE]["inputs"]["model"] = model_ref
    text_encode_inputs["clip"] = clip_ref

    prompt_graph[QWEN_INPAINT_NODE_GROW_MASK]["inputs"]["expand"] = max(0, int(mask_grow))
    prompt_graph[QWEN_INPAINT_NODE_GROW_MASK]["inputs"]["tapered_corners"] = True

    used_blur = int(mask_blur)
    if used_blur <= 0:
        prompt_graph.pop(QWEN_INPAINT_NODE_MASK_TO_IMAGE, None)
        prompt_graph.pop(QWEN_INPAINT_NODE_MASK_BLUR, None)
        prompt_graph.pop(QWEN_INPAINT_NODE_BLUR_TO_MASK, None)
        prompt_graph[QWEN_INPAINT_NODE_COMPOSITE]["inputs"]["mask"] = [
            QWEN_INPAINT_NODE_GROW_MASK,
            0,
        ]
    else:
        blur_px = max(1, min(31, used_blur))
        sigma = round(max(0.1, min(10.0, blur_px / 3.0)), 1)
        prompt_graph[QWEN_INPAINT_NODE_MASK_BLUR]["inputs"]["blur_radius"] = blur_px
        prompt_graph[QWEN_INPAINT_NODE_MASK_BLUR]["inputs"]["sigma"] = sigma
        prompt_graph[QWEN_INPAINT_NODE_COMPOSITE]["inputs"]["mask"] = [
            QWEN_INPAINT_NODE_BLUR_TO_MASK,
            0,
        ]

    used_grain = round(max(0.0, min(0.15, float(grain_strength or 0.0))), 4)
    if used_grain <= 0.0:
        prompt_graph.pop(QWEN_INPAINT_NODE_GRAIN, None)
        prompt_graph[QWEN_INPAINT_NODE_COMPOSITE]["inputs"]["source"] = [
            QWEN_INPAINT_NODE_SCALE_OUT,
            0,
        ]
    else:
        prompt_graph[QWEN_INPAINT_NODE_GRAIN]["inputs"]["image"] = [
            QWEN_INPAINT_NODE_SCALE_OUT,
            0,
        ]
        prompt_graph[QWEN_INPAINT_NODE_GRAIN]["inputs"]["seed"] = max(0, int(seed))
        prompt_graph[QWEN_INPAINT_NODE_GRAIN]["inputs"]["strength"] = used_grain
        prompt_graph[QWEN_INPAINT_NODE_COMPOSITE]["inputs"]["source"] = [
            QWEN_INPAINT_NODE_GRAIN,
            0,
        ]

    return prompt_graph


def _configure_power_lora_node(
    node: dict[str, Any],
    model_ref: list[Any],
    loras: list[tuple[str, float]] | None,
) -> None:
    """Populate a 3-slot MODEL-only Power Lora Loader (rgthree) node."""
    slots = list(loras or [])[:3]
    while len(slots) < 3:
        slots.append(("None", 0.0))
    inputs: dict[str, Any] = {"model": model_ref}
    for idx, (lora_name, strength) in enumerate(slots, start=1):
        enabled = bool(lora_name and lora_name != "None" and float(strength) != 0.0)
        inputs[f"lora_{idx}"] = {
            "on": enabled,
            "lora": lora_name if enabled else "None",
            "strength": float(strength) if enabled else 0.0,
        }
    node["inputs"] = inputs


def build_wan_i2v_graph(
    template: dict[str, Any],
    uploaded_image_name: str,
    prompt_text: str,
    negative_prompt: str,
    width: int,
    height: int,
    frame_count: int,
    seed: int,
    mode: str = WAN_MODE_LIGHTNING,
    shift: float = WAN_DEFAULT_SHIFT,
    lightning_low_strength: float = WAN_DEFAULT_LIGHTNING_LOW_STRENGTH,
    high_loras: list[tuple[str, float]] | None = None,
    low_loras: list[tuple[str, float]] | None = None,
) -> dict[str, Any]:
    """Build a Wan 2.2 I2V 14B dual-expert ComfyUI API graph with split High/Low Power Lora Loaders."""
    prompt_graph = copy.deepcopy(template)
    use_lightning = mode == WAN_MODE_LIGHTNING

    prompt_graph[WAN_NODE_LOAD_IMAGE]["inputs"]["image"] = uploaded_image_name
    prompt_graph[WAN_NODE_POS_PROMPT]["inputs"]["text"] = prompt_text
    prompt_graph[WAN_NODE_NEG_PROMPT]["inputs"]["text"] = (
        negative_prompt.strip() if negative_prompt else WAN_DEFAULT_NEG
    )

    prompt_graph[WAN_NODE_I2V]["inputs"]["width"] = int(width)
    prompt_graph[WAN_NODE_I2V]["inputs"]["height"] = int(height)
    prompt_graph[WAN_NODE_I2V]["inputs"]["length"] = int(frame_count)
    prompt_graph[WAN_NODE_I2V]["inputs"]["batch_size"] = 1

    high_model_ref: list[Any] = [WAN_NODE_UNET_HIGH, 0]
    low_model_ref: list[Any] = [WAN_NODE_UNET_LOW, 0]

    if use_lightning:
        prompt_graph[WAN_NODE_LORA_HIGH]["inputs"]["model"] = high_model_ref
        prompt_graph[WAN_NODE_LORA_HIGH]["inputs"]["lora_name"] = WAN_LORA_LIGHTNING_HIGH
        prompt_graph[WAN_NODE_LORA_HIGH]["inputs"]["strength_model"] = 1.0
        high_model_ref = [WAN_NODE_LORA_HIGH, 0]

        used_low_speed = float(lightning_low_strength)
        if used_low_speed != 0.0:
            prompt_graph[WAN_NODE_LORA_LOW]["inputs"]["model"] = low_model_ref
            prompt_graph[WAN_NODE_LORA_LOW]["inputs"]["lora_name"] = WAN_LORA_LIGHTNING_LOW
            prompt_graph[WAN_NODE_LORA_LOW]["inputs"]["strength_model"] = used_low_speed
            low_model_ref = [WAN_NODE_LORA_LOW, 0]
        else:
            prompt_graph.pop(WAN_NODE_LORA_LOW, None)
    else:
        prompt_graph.pop(WAN_NODE_LORA_HIGH, None)
        prompt_graph.pop(WAN_NODE_LORA_LOW, None)

    _configure_power_lora_node(
        prompt_graph[WAN_NODE_POWER_LORA_HIGH], high_model_ref, high_loras
    )
    _configure_power_lora_node(
        prompt_graph[WAN_NODE_POWER_LORA_LOW], low_model_ref, low_loras
    )

    used_shift = max(0.5, float(shift))
    prompt_graph[WAN_NODE_SHIFT_HIGH]["inputs"]["model"] = [WAN_NODE_POWER_LORA_HIGH, 0]
    prompt_graph[WAN_NODE_SHIFT_HIGH]["inputs"]["shift"] = used_shift
    prompt_graph[WAN_NODE_SHIFT_LOW]["inputs"]["model"] = [WAN_NODE_POWER_LORA_LOW, 0]
    prompt_graph[WAN_NODE_SHIFT_LOW]["inputs"]["shift"] = used_shift

    total_steps = 4 if use_lightning else 20
    split_step = 2 if use_lightning else 10
    used_cfg = 1.0 if use_lightning else 3.5

    ks_high = prompt_graph[WAN_NODE_KSAMPLER_HIGH]["inputs"]
    ks_high["noise_seed"] = int(seed)
    ks_high["steps"] = total_steps
    ks_high["cfg"] = used_cfg
    ks_high["start_at_step"] = 0
    ks_high["end_at_step"] = split_step
    ks_high["add_noise"] = "enable"
    ks_high["return_with_leftover_noise"] = "enable"

    ks_low = prompt_graph[WAN_NODE_KSAMPLER_LOW]["inputs"]
    ks_low["noise_seed"] = int(seed)
    ks_low["steps"] = total_steps
    ks_low["cfg"] = used_cfg
    ks_low["start_at_step"] = split_step
    ks_low["end_at_step"] = 10000
    ks_low["add_noise"] = "disable"
    ks_low["return_with_leftover_noise"] = "disable"

    prompt_graph[WAN_NODE_CREATE_VIDEO]["inputs"]["fps"] = float(WAN_FPS)
    return prompt_graph


def upload_pil_image_to_comfyui(
    image: Image.Image, filename: str, comfyui_url: str = COMFYUI_URL
) -> str:
    """Upload a PIL image as PNG to ComfyUI /upload/image and return its server-side name."""
    buf = BytesIO()
    image.save(buf, format="PNG")
    buf.seek(0)

    resp = requests.post(
        f"{comfyui_url}/upload/image",
        files={"image": (filename, buf, "image/png")},
        data={"overwrite": "true"},
        timeout=60,
    )
    resp.raise_for_status()
    payload = resp.json()
    name = payload.get("name")
    if not name:
        raise RuntimeError(f"Unerwartete Upload-Antwort von ComfyUI: {payload}")
    subfolder = payload.get("subfolder", "")
    return f"{subfolder}/{name}" if subfolder else name


def submit_prompt(
    prompt_graph: dict[str, Any], client_id: str, comfyui_url: str = COMFYUI_URL
) -> str:
    """Queue a validated prompt graph on ComfyUI and return prompt_id."""
    resp = requests.post(
        f"{comfyui_url}/prompt",
        json={"prompt": prompt_graph, "client_id": client_id},
        timeout=30,
    )
    try:
        payload = resp.json()
    except ValueError:
        resp.raise_for_status()
        raise RuntimeError(f"Ungültige Antwort von /prompt: {resp.text}")

    if resp.status_code >= 400 or payload.get("node_errors"):
        raise RuntimeError(
            "ComfyUI lehnte den Workflow ab:\n"
            + json.dumps(payload, indent=2, ensure_ascii=False)
        )

    prompt_id = payload.get("prompt_id")
    if not prompt_id:
        raise RuntimeError(f"Keine prompt_id in Antwort erhalten: {payload}")
    return str(prompt_id)


def wait_for_result(
    prompt_id: str,
    comfyui_url: str = COMFYUI_URL,
    timeout_s: float = GENERATION_TIMEOUT_S,
) -> dict[str, Any]:
    """Poll ComfyUI /history/{prompt_id} until finished, errored, or timed out."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        resp = requests.get(f"{comfyui_url}/history/{prompt_id}", timeout=15)
        resp.raise_for_status()
        history = resp.json()
        if prompt_id in history:
            entry = history[prompt_id]
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(
                    "ComfyUI-Ausführungsfehler:\n"
                    + json.dumps(
                        status.get("messages", []), indent=2, ensure_ascii=False
                    )
                )
            if status.get("completed") or entry.get("outputs"):
                return entry
        time.sleep(1.5)
    raise TimeoutError(
        f"Zeitüberschreitung nach {int(timeout_s)}s beim Warten auf Prompt {prompt_id}."
    )


def fetch_output_image(
    history_entry: dict[str, Any],
    node_id: str,
    comfyui_url: str = COMFYUI_URL,
) -> Image.Image | None:
    """Download the first generated image for node_id from ComfyUI /view."""
    images = (
        history_entry.get("outputs", {})
        .get(str(node_id), {})
        .get("images", [])
    )
    if not images:
        return None
    meta = images[0]
    resp = requests.get(
        f"{comfyui_url}/view",
        params={
            "filename": meta["filename"],
            "subfolder": meta.get("subfolder", ""),
            "type": meta.get("type", "output"),
        },
        timeout=60,
    )
    resp.raise_for_status()
    return Image.open(BytesIO(resp.content)).convert("RGBA")


def fetch_output_video(
    history_entry: dict[str, Any],
    node_id: str,
    comfyui_url: str = COMFYUI_URL,
) -> str | None:
    """Download the first generated MP4 video for node_id from ComfyUI /view to a local path."""
    node_out = history_entry.get("outputs", {}).get(str(node_id), {})
    items = (
        node_out.get("videos")
        or node_out.get("images")
        or node_out.get("gifs")
        or []
    )
    if not items:
        return None
    meta = items[0]
    resp = requests.get(
        f"{comfyui_url}/view",
        params={
            "filename": meta["filename"],
            "subfolder": meta.get("subfolder", ""),
            "type": meta.get("type", "output"),
        },
        timeout=120,
    )
    resp.raise_for_status()
    GRADIO_TEMP_DIR.mkdir(parents=True, exist_ok=True)
    ext = Path(meta["filename"]).suffix or ".mp4"
    out_path = GRADIO_TEMP_DIR / f"wan22_{uuid.uuid4().hex[:10]}{ext}"
    out_path.write_bytes(resp.content)
    return str(out_path)


def run_qwen_edit(
    unet_name: str,
    realism_boost: bool,
    primary_image: Image.Image | None,
    ref_image: Image.Image | None,
    prompt_text: str,
    negative_prompt: str,
    lora_1: str,
    strength_1: float,
    lora_2: str,
    strength_2: float,
    steps: int | float,
    cfg: float,
    sampler_name: str,
    scheduler: str,
    cfg_norm_strength: float,
    seed_input: int | float,
    num_generations: int | float,
    resolution: int | float,
    cache_dtype: str,
    session_id: str | None,
) -> Iterator[tuple[list[tuple[Image.Image, str]], Image.Image | None, str]]:
    """Run 1..N sequential VRAM-safe ComfyUI Qwen-Image-2.1 jobs and stream results to Gallery."""
    started = time.monotonic()
    cancel_event = _get_cancel_event(session_id)
    cancel_event.clear()

    gallery_items: list[tuple[Image.Image, str]] = []
    latest_image: Image.Image | None = None

    try:
        prompt_clean = (prompt_text or "").strip()
        if not prompt_clean:
            raise ValueError("Bitte einen Änderungs-Prompt eingeben.")

        final_prompt = compose_qwen_prompt(prompt_clean, bool(realism_boost))
        used_unet = unet_name or QWEN_UNET_BF16
        total_runs = max(1, min(MAX_GENERATIONS, int(num_generations or 1)))
        raw_seed = int(seed_input) if seed_input is not None else -1
        used_steps = max(1, int(steps))
        used_cfg = max(1.0, float(cfg))
        used_sampler = sampler_name or QWEN_DEFAULT_SAMPLER
        used_scheduler = scheduler or QWEN_DEFAULT_SCHEDULER
        used_cfg_norm = max(0.0, float(cfg_norm_strength))
        used_resolution = max(0, int(resolution or 0))

        neg_final = negative_prompt or ""
        if realism_boost and used_cfg > 1.0 and not neg_final.strip():
            neg_final = QWEN_REALISM_NEG_DEFAULT

        lora_list: list[tuple[str, float]] = [
            (lora_1, float(strength_1)),
            (lora_2, float(strength_2)),
        ]
        active_loras = normalize_loras(lora_list)
        lora_label = (
            ", ".join(f"{name} ({strength:.2f})" for name, strength in active_loras)
            or "None"
        )
        cfg_norm_label = (
            f"CFGNorm={used_cfg_norm:.2f}"
            if (used_cfg > 1.0 and used_cfg_norm > 0.0)
            else "CFGNorm=aus"
        )

        _ensure_backend_vram_ready(f"{MODEL_QWEN}:{used_unet}")
        template = load_qwen_workflow_template()

        run_tag = uuid.uuid4().hex[:10]
        uploaded_image_name: str | None = None
        uploaded_ref_name: str | None = None

        if primary_image is not None:
            uploaded_image_name = upload_pil_image_to_comfyui(
                primary_image.convert("RGB"), f"qwen_input_{run_tag}.png"
            )
        if ref_image is not None:
            uploaded_ref_name = upload_pil_image_to_comfyui(
                ref_image.convert("RGB"), f"qwen_ref_{run_tag}.png"
            )

        object_info = fetch_object_info()
        used_seeds: list[int] = []
        last_prompt_id = ""
        client_id = str(uuid.uuid4())
        mode_tag = (
            "Multi-Ref-Edit"
            if (uploaded_image_name and uploaded_ref_name)
            else ("Bild-Edit" if uploaded_image_name else "Text-to-Image")
        )

        for run_idx in range(total_runs):
            run_seed = (
                random.randint(0, 2**53 - 1) if raw_seed < 0 else raw_seed + run_idx
            )
            used_seeds.append(run_seed)

            yield (
                gallery_items,
                latest_image,
                (
                    f"Läuft (Qwen-Image-2.1 | {mode_tag} | {used_unet}): Bild {run_idx + 1}/{total_runs} | "
                    f"Seed: {run_seed} | Steps: {used_steps} ({used_sampler}/{used_scheduler}) | "
                    f"CFG: {used_cfg:.1f} ({cfg_norm_label}) | LoRAs: {lora_label}"
                ),
            )

            prompt_graph = build_qwen_edit_graph(
                template=template,
                uploaded_image_name=uploaded_image_name,
                uploaded_ref_image_name=uploaded_ref_name,
                prompt_text=final_prompt,
                negative_prompt=neg_final,
                seed=run_seed,
                loras=lora_list,
                unet_name=used_unet,
                steps=used_steps,
                cfg=used_cfg,
                sampler_name=used_sampler,
                scheduler=used_scheduler,
                cfg_norm_strength=used_cfg_norm,
                resolution=used_resolution,
                cache_dtype=cache_dtype,
            )

            validation_errors = validate_workflow_against_object_info(
                prompt_graph, object_info
            )
            if validation_errors:
                raise ValueError(
                    "Qwen-Workflow-Validierung gegen /object_info fehlgeschlagen:\n- "
                    + "\n- ".join(validation_errors)
                )

            last_prompt_id = submit_prompt(prompt_graph, client_id)
            history_entry = wait_for_result(last_prompt_id)
            result_img = fetch_output_image(history_entry, QWEN_NODE_SAVE_IMAGE)
            if result_img is None:
                raise RuntimeError(
                    f"Kein Ergebnisbild von Output-Node '{QWEN_NODE_SAVE_IMAGE}' erhalten."
                )

            latest_image = result_img
            gallery_items.append((result_img, f"Qwen #{run_idx + 1} | Seed {run_seed}"))
            elapsed = time.monotonic() - started
            seeds_str = ", ".join(str(s) for s in used_seeds)

            if cancel_event.is_set() and run_idx + 1 < total_runs:
                status_msg = (
                    f"ABGEBROCHEN nach {run_idx + 1}/{total_runs} Bildern | Qwen-Image-2.1 ({mode_tag}, {used_unet}) | "
                    f"Seeds: {seeds_str} | Steps: {used_steps} ({used_sampler}/{used_scheduler}) | "
                    f"CFG: {used_cfg:.1f} ({cfg_norm_label}) | LoRAs: {lora_label} | Dauer: {elapsed:.1f}s"
                )
                yield gallery_items, latest_image, status_msg
                return

            done_prefix = (
                f"OK ({run_idx + 1}/{total_runs})"
                if run_idx + 1 == total_runs
                else f"Fertig: {run_idx + 1}/{total_runs} (nächstes Bild startet...)"
            )
            status_msg = (
                f"{done_prefix} | Qwen-Image-2.1 ({mode_tag}, {used_unet}) | Seeds: {seeds_str} | "
                f"Steps: {used_steps} ({used_sampler}/{used_scheduler}) | CFG: {used_cfg:.1f} ({cfg_norm_label}) | "
                f"Auflösung: {used_resolution} | Realismus-Boost: {'an' if realism_boost else 'aus'} | "
                f"LoRAs: {lora_label} | Dauer: {elapsed:.1f}s | Letzte Prompt-ID: {last_prompt_id}"
            )
            yield gallery_items, latest_image, status_msg

    except Exception as exc:  # noqa: BLE001
        yield gallery_items, latest_image, f"FEHLER (Qwen-Image-2.1):\n{exc}"


def run_qwen_contour_inpaint(
    unet_name: str,
    realism_boost: bool,
    editor_value: Any,
    mask_override: Image.Image | None,
    prompt_text: str,
    negative_prompt: str,
    lora_1: str,
    strength_1: float,
    lora_2: str,
    strength_2: float,
    denoise: float,
    mask_blur: int | float,
    mask_grow: int | float,
    grain_strength: float,
    steps: int | float,
    cfg: float,
    sampler_name: str,
    scheduler: str,
    cfg_norm_strength: float,
    seed_input: int | float,
    num_generations: int | float,
    resolution: int | float,
    cache_dtype: str,
    session_id: str | None,
) -> Iterator[tuple[list[tuple[Image.Image, str]], Image.Image | None, str]]:
    """Run 1..N contour- and fold-preserving Qwen-Image-2.1 Img2Img + Masked Stitch-Back jobs."""
    started = time.monotonic()
    cancel_event = _get_cancel_event(session_id)
    cancel_event.clear()

    gallery_items: list[tuple[Image.Image, str]] = []
    latest_image: Image.Image | None = None

    try:
        prompt_clean = (prompt_text or "").strip()
        if not prompt_clean:
            raise ValueError("Bitte einen Inpainting-Prompt eingeben.")

        orig_rgb, mask_rgb = extract_editor_image_and_mask(editor_value, mask_override)
        orig_w, orig_h = orig_rgb.size

        final_prompt = compose_qwen_prompt(prompt_clean, bool(realism_boost))
        used_unet = unet_name or QWEN_UNET_BF16
        total_runs = max(1, min(MAX_GENERATIONS, int(num_generations or 1)))
        raw_seed = int(seed_input) if seed_input is not None else -1
        used_steps = max(1, int(steps))
        used_cfg = max(1.0, float(cfg))
        used_sampler = sampler_name or QWEN_DEFAULT_SAMPLER
        used_scheduler = scheduler or QWEN_DEFAULT_SCHEDULER
        used_cfg_norm = max(0.0, float(cfg_norm_strength))
        used_resolution = max(0, int(resolution or 0))
        used_denoise = max(0.05, min(1.0, float(denoise)))
        used_blur = max(0, min(32, int(mask_blur)))
        used_grow = max(0, min(24, int(mask_grow)))
        used_grain = round(max(0.0, min(0.15, float(grain_strength or 0.0))), 4)
        grain_label = f"{used_grain:.2f}" if used_grain > 0.0 else "aus"
        work_w, work_h = compute_qwen_work_dimensions(orig_w, orig_h, used_resolution)

        neg_final = negative_prompt or ""
        if realism_boost and used_cfg > 1.0 and not neg_final.strip():
            neg_final = QWEN_REALISM_NEG_DEFAULT

        lora_list: list[tuple[str, float]] = [
            (lora_1, float(strength_1)),
            (lora_2, float(strength_2)),
        ]
        active_loras = normalize_loras(lora_list)
        lora_label = (
            ", ".join(f"{name} ({strength:.2f})" for name, strength in active_loras)
            or "None"
        )
        cfg_norm_label = (
            f"CFGNorm={used_cfg_norm:.2f}"
            if (used_cfg > 1.0 and used_cfg_norm > 0.0)
            else "CFGNorm=aus"
        )

        # Keep same backend family key as Qwen Edit so VRAM is preserved across both Qwen profiles
        _ensure_backend_vram_ready(f"{MODEL_QWEN}:{used_unet}")
        template = load_qwen_inpaint_workflow_template()

        run_tag = uuid.uuid4().hex[:10]
        uploaded_image_name = upload_pil_image_to_comfyui(
            orig_rgb, f"qwen_inpaint_orig_{run_tag}.png"
        )
        uploaded_mask_name = upload_pil_image_to_comfyui(
            mask_rgb, f"qwen_inpaint_mask_{run_tag}.png"
        )

        object_info = fetch_object_info()
        used_seeds: list[int] = []
        last_prompt_id = ""
        client_id = str(uuid.uuid4())

        for run_idx in range(total_runs):
            run_seed = (
                random.randint(0, 2**53 - 1) if raw_seed < 0 else raw_seed + run_idx
            )
            used_seeds.append(run_seed)

            yield (
                gallery_items,
                latest_image,
                (
                    f"Läuft (Qwen-Image-2.1 Kontur-Inpaint | {used_unet}): Bild {run_idx + 1}/{total_runs} | "
                    f"Original {orig_w}×{orig_h} → Work {work_w}×{work_h} | Denoise: {used_denoise:.2f} | "
                    f"Mask Grow: {used_grow}px, Blur: {used_blur}px | Grain: {grain_label} | Seed: {run_seed} | "
                    f"Steps: {used_steps} ({used_sampler}/{used_scheduler}) | CFG: {used_cfg:.1f} ({cfg_norm_label}) | "
                    f"LoRAs: {lora_label}"
                ),
            )

            prompt_graph = build_qwen_contour_inpaint_graph(
                template=template,
                uploaded_image_name=uploaded_image_name,
                uploaded_mask_name=uploaded_mask_name,
                orig_width=orig_w,
                orig_height=orig_h,
                prompt_text=final_prompt,
                negative_prompt=neg_final,
                seed=run_seed,
                loras=lora_list,
                denoise=used_denoise,
                mask_blur=used_blur,
                mask_grow=used_grow,
                grain_strength=used_grain,
                unet_name=used_unet,
                steps=used_steps,
                cfg=used_cfg,
                sampler_name=used_sampler,
                scheduler=used_scheduler,
                cfg_norm_strength=used_cfg_norm,
                resolution=used_resolution,
                cache_dtype=cache_dtype,
            )

            validation_errors = validate_workflow_against_object_info(
                prompt_graph, object_info
            )
            if validation_errors:
                raise ValueError(
                    "Qwen-Kontur-Inpaint-Workflow-Validierung gegen /object_info fehlgeschlagen:\n- "
                    + "\n- ".join(validation_errors)
                )

            last_prompt_id = submit_prompt(prompt_graph, client_id)
            history_entry = wait_for_result(last_prompt_id)
            result_img = fetch_output_image(history_entry, QWEN_NODE_SAVE_IMAGE)
            if result_img is None:
                raise RuntimeError(
                    f"Kein Ergebnisbild von Output-Node '{QWEN_NODE_SAVE_IMAGE}' erhalten."
                )

            latest_image = result_img
            gallery_items.append(
                (result_img, f"Kontur-Inpaint #{run_idx + 1} | Seed {run_seed}")
            )
            elapsed = time.monotonic() - started
            seeds_str = ", ".join(str(s) for s in used_seeds)

            if cancel_event.is_set() and run_idx + 1 < total_runs:
                status_msg = (
                    f"ABGEBROCHEN nach {run_idx + 1}/{total_runs} Bildern | Qwen Kontur-Inpaint ({used_unet}) | "
                    f"Denoise: {used_denoise:.2f} | Grow: {used_grow}px | Blur: {used_blur}px | Grain: {grain_label} | "
                    f"Seeds: {seeds_str} | Dauer: {elapsed:.1f}s"
                )
                yield gallery_items, latest_image, status_msg
                return

            done_prefix = (
                f"OK ({run_idx + 1}/{total_runs})"
                if run_idx + 1 == total_runs
                else f"Fertig: {run_idx + 1}/{total_runs} (nächstes Bild startet...)"
            )
            status_msg = (
                f"{done_prefix} | Qwen Kontur-Inpaint ({used_unet}) | {orig_w}×{orig_h} (Work {work_w}×{work_h}) | "
                f"Denoise: {used_denoise:.2f} | Mask Grow: {used_grow}px | Blur: {used_blur}px | Grain: {grain_label} | "
                f"Seeds: {seeds_str} | Steps: {used_steps} ({used_sampler}/{used_scheduler}) | "
                f"CFG: {used_cfg:.1f} ({cfg_norm_label}) | LoRAs: {lora_label} | "
                f"Dauer: {elapsed:.1f}s | Letzte Prompt-ID: {last_prompt_id}"
            )
            yield gallery_items, latest_image, status_msg

    except Exception as exc:  # noqa: BLE001
        yield gallery_items, latest_image, f"FEHLER (Qwen Kontur-Inpaint):\n{exc}"


def run_wan_i2v(
    start_image: Image.Image | None,
    prompt_text: str,
    negative_prompt: str,
    mode: str,
    duration_s: float,
    resolution_preset: str,
    seed_input: int | float,
    shift: float,
    lightning_low_strength: float,
    high_lora_1: str,
    high_strength_1: float,
    high_lora_2: str,
    high_strength_2: float,
    high_lora_3: str,
    high_strength_3: float,
    low_lora_1: str,
    low_strength_1: float,
    low_lora_2: str,
    low_strength_2: float,
    low_lora_3: str,
    low_strength_3: float,
    session_id: str | None,
) -> Iterator[tuple[str | None, str]]:
    """Run a Wan 2.2 I2V 14B ComfyUI job and return the generated H.264 MP4 video."""
    started = time.monotonic()
    cancel_event = _get_cancel_event(session_id)
    cancel_event.clear()

    try:
        if start_image is None:
            raise ValueError(
                "Bitte ein Startbild hochladen oder aus Qwen-Image-2.1 übernehmen."
            )
        prompt_clean = (prompt_text or "").strip()
        if not prompt_clean:
            raise ValueError(
                "Bitte einen Bewegungs-Prompt eingeben (z. B. Kamerabewegung + Aktion)."
            )

        rgb_img = start_image.convert("RGB")
        width, height = compute_wan_dimensions(rgb_img, resolution_preset)
        frame_count = compute_wan_frame_count(duration_s, WAN_FPS)
        raw_seed = int(seed_input) if seed_input is not None else -1
        run_seed = random.randint(0, 2**53 - 1) if raw_seed < 0 else raw_seed

        high_loras = [
            (high_lora_1, float(high_strength_1)),
            (high_lora_2, float(high_strength_2)),
            (high_lora_3, float(high_strength_3)),
        ]
        low_loras = [
            (low_lora_1, float(low_strength_1)),
            (low_lora_2, float(low_strength_2)),
            (low_lora_3, float(low_strength_3)),
        ]
        active_high = normalize_loras(high_loras)
        active_low = normalize_loras(low_loras)
        high_label = (
            ", ".join(f"{Path(n).name} ({s:.2f})" for n, s in active_high) or "None"
        )
        low_label = (
            ", ".join(f"{Path(n).name} ({s:.2f})" for n, s in active_low) or "None"
        )
        used_low_speed = float(lightning_low_strength)

        yield (
            None,
            (
                f"Läuft (Wan 2.2 I2V 14B | {mode}): {width}×{height} | "
                f"{frame_count} Frames (~{frame_count / WAN_FPS:.1f}s @ {WAN_FPS} FPS) | "
                f"Seed: {run_seed} | Low-Speed: {used_low_speed:.2f} | "
                f"High: {high_label} | Low: {low_label}..."
            ),
        )

        _ensure_backend_vram_ready(MODEL_WAN)
        template = load_wan_workflow_template()

        run_tag = uuid.uuid4().hex[:10]
        uploaded_image_name = upload_pil_image_to_comfyui(
            rgb_img, f"wan_start_{run_tag}.png"
        )
        object_info = fetch_object_info()

        prompt_graph = build_wan_i2v_graph(
            template=template,
            uploaded_image_name=uploaded_image_name,
            prompt_text=prompt_clean,
            negative_prompt=negative_prompt or WAN_DEFAULT_NEG,
            width=width,
            height=height,
            frame_count=frame_count,
            seed=run_seed,
            mode=mode,
            shift=float(shift),
            lightning_low_strength=used_low_speed,
            high_loras=high_loras,
            low_loras=low_loras,
        )

        validation_errors = validate_workflow_against_object_info(
            prompt_graph, object_info
        )
        if validation_errors:
            raise ValueError(
                "Wan-2.2-Workflow-Validierung gegen /object_info fehlgeschlagen:\n- "
                + "\n- ".join(validation_errors)
            )

        prompt_id = submit_prompt(prompt_graph, str(uuid.uuid4()))
        history_entry = wait_for_result(prompt_id)
        video_path = fetch_output_video(history_entry, WAN_NODE_SAVE_VIDEO)
        if video_path is None:
            raise RuntimeError(
                f"Kein Video-Output von Node '{WAN_NODE_SAVE_VIDEO}' erhalten."
            )

        elapsed = time.monotonic() - started
        status_msg = (
            f"OK (Wan 2.2 I2V 14B) | Modus: {mode} | {width}×{height} | "
            f"{frame_count} Frames ({WAN_FPS} FPS) | Seed: {run_seed} | "
            f"Shift: {float(shift):.1f} | Low-Speed: {used_low_speed:.2f} | "
            f"High: {high_label} | Low: {low_label} | "
            f"Dauer: {elapsed:.1f}s | Prompt-ID: {prompt_id}"
        )
        yield video_path, status_msg

    except Exception as exc:  # noqa: BLE001
        yield None, f"FEHLER (Wan 2.2 I2V):\n{exc}"


def build_ui() -> gr.Blocks:
    """Create the Gradio Blocks application for Qwen-Image-2.1 and Wan 2.2 I2V 14B."""
    initial_loras = scan_non_wan22_loras()
    initial_wan_high_loras = scan_wan22_high_loras()
    initial_wan_low_loras = scan_wan22_low_loras()
    initial_qwen_unets = scan_qwen_unets()
    default_qwen_lora = (
        QWEN_DEFAULT_LORA if QWEN_DEFAULT_LORA in initial_loras else "None"
    )
    initial_wan_preset = (
        WAN_PRESET_REALISM
        if WAN_LORA_ANATOMY_HIGH in initial_wan_high_loras
        else WAN_PRESET_PUR
    )
    init_h_slots, init_l_slots, init_low_speed = _resolve_wan_preset_slots(
        initial_wan_preset, initial_wan_high_loras, initial_wan_low_loras
    )
    initial_trigger_md = format_wan_trigger_info(
        init_h_slots[0][0],
        init_h_slots[0][1],
        init_h_slots[1][0],
        init_h_slots[1][1],
        init_h_slots[2][0],
        init_h_slots[2][1],
        init_l_slots[0][0],
        init_l_slots[0][1],
        init_l_slots[1][0],
        init_l_slots[1][1],
        init_l_slots[2][0],
        init_l_slots[2][1],
    )

    with gr.Blocks(title="Qwen-Image-2.1 & Wan 2.2 I2V Studio") as demo:
        session_id_state = gr.State(value=lambda: str(uuid.uuid4()))
        last_qwen_image_state = gr.State(value=None)
        active_model_state = gr.State(value=MODEL_QWEN)

        gr.Markdown("## Qwen-Image-2.1 & Wan 2.2 I2V 14B Studio (ComfyUI Backend)")

        with gr.Row():
            model_select = gr.Dropdown(
                choices=[MODEL_QWEN, MODEL_WAN, MODEL_QWEN_INPAINT],
                value=MODEL_QWEN,
                label="Aktives Modell",
                info="Wechselt zwischen Qwen Bild-Edit/T2I, Qwen Kontur- & Falten-Inpaint und Wan 2.2 Video. Leert VRAM (/free) nur beim Wechsel zwischen Qwen und Wan.",
                interactive=True,
                scale=4,
            )
            free_vram_btn = gr.Button(
                "VRAM / RAM jetzt leeren (/free)",
                variant="secondary",
                scale=1,
            )

        with gr.Row():
            with gr.Column(scale=1):
                with gr.Column(visible=True) as qwen_panel:
                    with gr.Row():
                        qwen_unet_in = gr.Dropdown(
                            label="Qwen Diffusion-Modell",
                            info="BF16 = feinste Hautporen & Textur (32-GB-GPU). INT8 = halber VRAM-Bedarf, minimal glatter (24-GB-GPU).",
                            choices=initial_qwen_unets,
                            value=initial_qwen_unets[0],
                            scale=3,
                        )
                        qwen_realism_in = gr.Checkbox(
                            label="Fotorealismus-Boost",
                            info="Hängt automatisch Hautporen-/Filmgrain-Begriffe an den Prompt und aktiviert den Anti-Plastik-Negativ-Prompt.",
                            value=True,
                            scale=2,
                        )
                    with gr.Row():
                        qwen_preset_turbo_btn = gr.Button(
                            "Preset: Turbo (8 Steps, CFG 1.0, Omni + 8-Step LoRA)",
                            variant="secondary",
                        )
                        qwen_preset_quality_btn = gr.Button(
                            "Preset: Max-Qualität (35 Steps, CFG 3.5 + CFGNorm)",
                            variant="secondary",
                        )
                    qwen_image_in = gr.Image(
                        label="Eingabebild (<image1> – Edit-Ziel; leer lassen für reines Text-to-Image)",
                        type="pil",
                        image_mode="RGB",
                        sources=("upload", "clipboard"),
                    )
                    with gr.Accordion("Optionales Referenzbild (<image2>)", open=False):
                        qwen_ref_image_in = gr.Image(
                            label="Referenzbild (<image2> – z. B. Outfit/Stil, im Prompt als <image2> ansprechen)",
                            type="pil",
                            image_mode="RGB",
                            sources=("upload", "clipboard"),
                        )
                    qwen_prompt_in = gr.Textbox(
                        label="Änderungs-Prompt",
                        info="Beschreibe gezielt was geändert wird und was gleich bleiben soll (bei 2 Bildern <image1> und <image2> nennen).",
                        lines=4,
                        placeholder="z. B. Ändere das Outfit zu ..., behalte Gesicht, Pose, Körperproportionen und Beleuchtung bei (bei 2 Bildern <image1> und <image2> verwenden)",
                    )
                    with gr.Row():
                        gr.Markdown("### Qwen-Image-2.1 LoRA (/workspace/ComfyUI/models/loras)")
                        qwen_refresh_btn = gr.Button("LoRAs aktualisieren", scale=1)
                    with gr.Row():
                        qwen_lora_1_in = gr.Dropdown(
                            label="LoRA 1 (Standard: Uncensored-Omni-LoRA)",
                            info="Haupt-Adapter für unzensiertes Editing & T2I.",
                            choices=initial_loras,
                            value=default_qwen_lora,
                            scale=3,
                        )
                        qwen_strength_1_in = gr.Slider(
                            label="Stärke 1",
                            info="Niedriger (0.7–0.85) = natürlicherer Basis-Fotolook. Höher (1.0+) = stärkere LoRA-Prompttreue, teils glatter.",
                            minimum=0.0,
                            maximum=2.0,
                            step=0.05,
                            value=0.80,
                            scale=2,
                        )
                    with gr.Row():
                        qwen_lora_2_in = gr.Dropdown(
                            label="LoRA 2 (optional, z. B. 8-Step Turbo)",
                            info="Zusatz-LoRA (z. B. chatrlabs-omni-turbo-8step-fp32 für 8 Steps bei CFG 1.0).",
                            choices=initial_loras,
                            value="None",
                            scale=3,
                        )
                        qwen_strength_2_in = gr.Slider(
                            label="Stärke 2",
                            info="Einfluss von LoRA 2 (für 8-Step Turbo exakt 1.0 verwenden).",
                            minimum=0.0,
                            maximum=2.0,
                            step=0.05,
                            value=1.0,
                            scale=2,
                        )
                    with gr.Row():
                        qwen_steps_in = gr.Slider(
                            label="Steps",
                            info="Mehr Steps (30–40) = feinere Haut-/Stoffdetails, längere Laufzeit. Mit Turbo-LoRA genau 8 Steps.",
                            minimum=4,
                            maximum=50,
                            step=1,
                            value=QWEN_DEFAULT_STEPS,
                        )
                        qwen_cfg_in = gr.Slider(
                            label="CFG",
                            info="Prompt-Strenge. 1.0 = schnell/Turbo (Negativ-Prompt aus). 3.0–4.0 = mehr Detail & Negativ-Prompt aktiv. Zu hoch (>5) = künstlich/hart.",
                            minimum=1.0,
                            maximum=10.0,
                            step=0.5,
                            value=QWEN_DEFAULT_CFG,
                        )
                        qwen_seed_in = gr.Number(
                            label="Seed (-1 = Zufall)",
                            info="Gleicher Seed + gleiche Regler = identisches Bild zum gezielten Feinjustieren.",
                            value=-1,
                            precision=0,
                        )
                    qwen_num_generations_in = gr.Slider(
                        label="Anzahl Generierungen",
                        info="Erzeugt N Varianten nacheinander (VRAM-sicher) mit hochzählendem/zufälligem Seed.",
                        minimum=1,
                        maximum=MAX_GENERATIONS,
                        step=1,
                        value=1,
                    )
                    with gr.Accordion(
                        "Erweitert (Qwen-Image-2.1: Sampler, CFGNorm, Negativ-Prompt)",
                        open=False,
                    ):
                        with gr.Row():
                            qwen_sampler_in = gr.Dropdown(
                                label="Sampler",
                                info="res_multistep = feinste Hauttextur; euler = schneller & stabiler Standard (auch für Turbo).",
                                choices=QWEN_SAMPLER_CHOICES,
                                value=QWEN_DEFAULT_SAMPLER,
                            )
                            qwen_scheduler_in = gr.Dropdown(
                                label="Scheduler",
                                info="beta = mehr Feindetails am Ende (realistischere Haut); simple = Standard für Turbo.",
                                choices=QWEN_SCHEDULER_CHOICES,
                                value=QWEN_DEFAULT_SCHEDULER,
                            )
                            qwen_cfg_norm_in = gr.Slider(
                                label="CFGNorm Stärke",
                                info="Aktiv ab CFG > 1.0. Verhindert übersättigte/wachsartige Haut bei höherem CFG (1.0 = empfohlen, 0 = aus).",
                                minimum=0.0,
                                maximum=2.0,
                                step=0.05,
                                value=QWEN_DEFAULT_CFG_NORM,
                            )
                        qwen_neg_prompt_in = gr.Textbox(
                            label="Negativ-Prompt (aktiv ab CFG > 1.0)",
                            info="Unterdrückt unerwünschte Artefakte wie Plastik-Haut oder Glanz. Wird bei CFG 1.0 ignoriert.",
                            lines=2,
                            value=QWEN_REALISM_NEG_DEFAULT,
                            placeholder=QWEN_REALISM_NEG_DEFAULT,
                        )
                        with gr.Row():
                            qwen_resolution_in = gr.Dropdown(
                                label="Ziel-Auflösung (Pixelbudget)",
                                info="0 = Originalgröße erhalten (schärfste Textur). Höhere Werte = mehr Detail, aber länger & mehr VRAM.",
                                choices=[0, 1024, 1280, 1536, 2048],
                                value=QWEN_DEFAULT_RESOLUTION,
                            )
                            qwen_cache_dtype_in = gr.Dropdown(
                                label="KV-Cache Präzision",
                                info="default = verlustfrei. int8/int4 halbiert/viertelt Cache-VRAM (nur bei knappen 24 GB nötig).",
                                choices=["default", "int8", "int4"],
                                value="default",
                            )
                    with gr.Row():
                        qwen_run_btn = gr.Button(
                            "Generieren (Qwen-Image-2.1)",
                            variant="primary",
                            scale=3,
                        )
                        qwen_cancel_btn = gr.Button(
                            "Abbrechen",
                            variant="stop",
                            scale=1,
                        )

                with gr.Column(visible=False) as wan_panel:
                    wan_preset_in = gr.Dropdown(
                        label="Wan 2.2 LoRA-Preset",
                        info="Befüllt High-/Low-Noise-LoRAs samt konservativer Start-Stärken (Summe High ≤ 1.3, Summe Low ≤ 1.0, Low-Speed = 0.6).",
                        choices=WAN_PRESET_CHOICES,
                        value=initial_wan_preset,
                        interactive=True,
                    )
                    wan_trigger_info_md = gr.Markdown(value=initial_trigger_md)
                    wan_mode_in = gr.Radio(
                        choices=[WAN_MODE_LIGHTNING, WAN_MODE_QUALITY],
                        value=WAN_MODE_LIGHTNING,
                        label="Wan 2.2 I2V Modus",
                        info="Lightning (4 Steps, CFG 1.0) = sehr schnell, aber Negativ-Prompt inaktiv & oft übertriebene Proportionen. Qualität (20 Steps, CFG 3.5) = langsamer, aber präzisere Anatomie & Negativ-Prompt aktiv.",
                    )
                    wan_image_in = gr.Image(
                        label="Startbild für Image-to-Video",
                        type="pil",
                        image_mode="RGB",
                        sources=("upload", "clipboard"),
                    )
                    wan_prompt_in = gr.Textbox(
                        label="Bewegungs- & Kamera-Prompt",
                        info="Beschreibe ruhige, konkrete Bewegung + Kamerafahrt. Für natürliche Proportionen keine verstärkenden Größen-Wörter nutzen.",
                        lines=4,
                        placeholder="z. B. Subtle natural breathing, gentle head turn toward the camera, soft hair movement in a light breeze, slow cinematic dolly-in, natural realistic body proportions",
                    )
                    with gr.Row():
                        wan_duration_in = gr.Slider(
                            label="Videodauer (Sekunden @ 16 FPS)",
                            info="Längere Clips (4–5 s) brauchen linear mehr Rechenzeit & VRAM; kürzere Clips (2.5–3.5 s) bleiben konsistenter zum Startbild.",
                            minimum=2.0,
                            maximum=5.0,
                            step=0.5,
                            value=5.0,
                        )
                        wan_resolution_in = gr.Dropdown(
                            label="Video-Auflösung",
                            info="Auto 480p = schnell & stabil (~60–90 s). Auto 720p = deutlich schärfer, aber ca. 2.5–3× längere Laufzeit.",
                            choices=WAN_RES_CHOICES,
                            value=WAN_RES_AUTO_480P,
                        )
                        wan_seed_in = gr.Number(
                            label="Seed (-1 = Zufall)",
                            info="Fester Seed wiederholt dieselbe Bewegung/Kamera für gezielte Prompt- oder Shift-Tests.",
                            value=-1,
                            precision=0,
                        )
                    with gr.Accordion(
                        "Wan 2.2 LoRAs (High-Noise & Low-Noise + Speed-LoRA)",
                        open=True,
                    ):
                        with gr.Row():
                            wan_lightning_low_strength_in = gr.Slider(
                                label="LightX2V Speed-LoRA Stärke (Low-Noise-Pfad)",
                                info="Standard 0.60 statt 1.0, damit feine Hauttextur im Low-Noise-Pass nicht plattgebügelt wird (nur im Lightning-Modus aktiv).",
                                minimum=0.0,
                                maximum=1.5,
                                step=0.05,
                                value=init_low_speed,
                                scale=3,
                            )
                            wan_refresh_btn = gr.Button(
                                "Wan-LoRAs aktualisieren",
                                scale=1,
                            )
                        gr.Markdown(
                            "#### High-Noise LoRAs (`wan22/high/`, erste Steps: Bewegung/Physik/Anatomie — Summe ≤ 1.3)"
                        )
                        with gr.Row():
                            wan_lora_high_1_in = gr.Dropdown(
                                label="High LoRA 1",
                                choices=initial_wan_high_loras,
                                value=init_h_slots[0][0],
                                scale=3,
                            )
                            wan_strength_high_1_in = gr.Slider(
                                label="Stärke H1",
                                minimum=0.0,
                                maximum=1.5,
                                step=0.05,
                                value=init_h_slots[0][1],
                                scale=2,
                            )
                        with gr.Row():
                            wan_lora_high_2_in = gr.Dropdown(
                                label="High LoRA 2",
                                choices=initial_wan_high_loras,
                                value=init_h_slots[1][0],
                                scale=3,
                            )
                            wan_strength_high_2_in = gr.Slider(
                                label="Stärke H2",
                                minimum=0.0,
                                maximum=1.5,
                                step=0.05,
                                value=init_h_slots[1][1],
                                scale=2,
                            )
                        with gr.Row():
                            wan_lora_high_3_in = gr.Dropdown(
                                label="High LoRA 3",
                                choices=initial_wan_high_loras,
                                value=init_h_slots[2][0],
                                scale=3,
                            )
                            wan_strength_high_3_in = gr.Slider(
                                label="Stärke H3",
                                minimum=0.0,
                                maximum=1.5,
                                step=0.05,
                                value=init_h_slots[2][1],
                                scale=2,
                            )
                        gr.Markdown(
                            "#### Low-Noise LoRAs (`wan22/low/`, letzte Steps: Hauttextur/Feindetails — Summe ≤ 1.0)"
                        )
                        with gr.Row():
                            wan_lora_low_1_in = gr.Dropdown(
                                label="Low LoRA 1",
                                choices=initial_wan_low_loras,
                                value=init_l_slots[0][0],
                                scale=3,
                            )
                            wan_strength_low_1_in = gr.Slider(
                                label="Stärke L1",
                                minimum=0.0,
                                maximum=1.5,
                                step=0.05,
                                value=init_l_slots[0][1],
                                scale=2,
                            )
                        with gr.Row():
                            wan_lora_low_2_in = gr.Dropdown(
                                label="Low LoRA 2",
                                choices=initial_wan_low_loras,
                                value=init_l_slots[1][0],
                                scale=3,
                            )
                            wan_strength_low_2_in = gr.Slider(
                                label="Stärke L2",
                                minimum=0.0,
                                maximum=1.5,
                                step=0.05,
                                value=init_l_slots[1][1],
                                scale=2,
                            )
                        with gr.Row():
                            wan_lora_low_3_in = gr.Dropdown(
                                label="Low LoRA 3",
                                choices=initial_wan_low_loras,
                                value=init_l_slots[2][0],
                                scale=3,
                            )
                            wan_strength_low_3_in = gr.Slider(
                                label="Stärke L3",
                                minimum=0.0,
                                maximum=1.5,
                                step=0.05,
                                value=init_l_slots[2][1],
                                scale=2,
                            )
                    with gr.Accordion(
                        "Erweitert (Wan 2.2: Negativ-Prompt, Shift)",
                        open=False,
                    ):
                        wan_neg_prompt_in = gr.Textbox(
                            label="Negativ-Prompt (nur im 20-Step-Qualitätsmodus aktiv)",
                            info="Unterdrückt verzerrte Hände, übergroße Anatomie und Unschärfe (im 4-Step-Lightning-Modus bei CFG 1.0 wirkungslos).",
                            lines=2,
                            value=WAN_DEFAULT_NEG,
                        )
                        wan_shift_in = gr.Slider(
                            label="ModelSamplingSD3 Shift",
                            info="Niedriger (3.0–3.5) = bleibt enger an Startbild-Form & Proportionen, ruhigere Bewegung. Höher (5.0–8.0) = stärkere Bewegung, aber mehr Risiko für Form-/Größendrift.",
                            minimum=1.0,
                            maximum=12.0,
                            step=0.5,
                            value=WAN_DEFAULT_SHIFT,
                        )
                    wan_run_btn = gr.Button(
                        "Video generieren (Wan 2.2 I2V 14B)",
                        variant="primary",
                    )

                with gr.Column(visible=False) as qwen_inpaint_panel:
                    with gr.Row():
                        qwen_inpaint_preset_clothes_btn = gr.Button(
                            "Preset: Kleidung (Falten & Konturen)",
                            variant="secondary",
                        )
                        qwen_inpaint_preset_anatomy_btn = gr.Button(
                            "Preset: Anatomie / Haut (ohne Ghosting)",
                            variant="secondary",
                        )
                    with gr.Row():
                        qwen_inpaint_preset_sheer_btn = gr.Button(
                            "Preset: Durchscheinend (Falten, Unterwäsche & Konturen)",
                            variant="secondary",
                        )
                        qwen_inpaint_preset_sheer_pass2_btn = gr.Button(
                            "Preset: Durchscheinend Pass 2 (Feinschliff)",
                            variant="secondary",
                        )
                    with gr.Row():
                        qwen_inpaint_unet_in = gr.Dropdown(
                            label="Qwen Diffusion-Modell",
                            info="BF16 = feinste Stoff-/Hauttextur (32-GB-GPU). INT8 = halber VRAM-Bedarf (24-GB-GPU).",
                            choices=initial_qwen_unets,
                            value=initial_qwen_unets[0],
                            scale=3,
                        )
                        qwen_inpaint_realism_in = gr.Checkbox(
                            label="Fotorealismus-Boost",
                            info="Hängt automatisch Foto-Textur/Filmgrain an den Prompt und aktiviert den Anti-Plastik-Negativ-Prompt.",
                            value=True,
                            scale=2,
                        )
                    qwen_inpaint_editor_in = gr.ImageEditor(
                        label="Originalbild + Pinsel-Maskierung (Kleidungsstück übermalen)",
                        type="pil",
                        image_mode="RGBA",
                        format="png",
                        sources=("upload", "clipboard"),
                        transforms=(),
                        brush=gr.Brush(
                            default_size=40,
                            colors=[
                                "rgba(255, 50, 50, 0.65)",
                                "rgba(255, 255, 255, 0.75)",
                            ],
                            default_color="rgba(255, 50, 50, 0.65)",
                            color_mode="fixed",
                        ),
                        eraser=gr.Eraser(default_size=40),
                        height=560,
                    )
                    with gr.Accordion(
                        "Optional: Fertige binäre Auto-Maske hochladen (überschreibt Pinsel)",
                        open=False,
                    ):
                        qwen_inpaint_mask_override_in = gr.Image(
                            label="Binäre Maske (Weiß = Inpaint, Schwarz = Original behalten)",
                            type="pil",
                            image_mode="L",
                            sources=("upload", "clipboard"),
                        )
                    qwen_inpaint_prompt_in = gr.Textbox(
                        label="Inpainting-Prompt (Kleidung / Material / Falten)",
                        info="Beschreibe den gewünschten Stoff/Look im maskierten Bereich – Original-Falten und Schatten bleiben über Denoise erhalten.",
                        lines=4,
                        placeholder="z. B. sheer black lace bralette fabric, realistic textile weave, preserving natural folds and shadows",
                    )
                    with gr.Row():
                        gr.Markdown("### Qwen-Image-2.1 LoRA (/workspace/ComfyUI/models/loras)")
                        qwen_inpaint_refresh_btn = gr.Button("LoRAs aktualisieren", scale=1)
                    with gr.Row():
                        qwen_inpaint_lora_1_in = gr.Dropdown(
                            label="LoRA 1 (Standard: Uncensored-Omni-LoRA)",
                            info="Haupt-Adapter für unzensiertes Editing.",
                            choices=initial_loras,
                            value="None",
                            scale=3,
                        )
                        qwen_inpaint_strength_1_in = gr.Slider(
                            label="Stärke 1",
                            minimum=0.0,
                            maximum=2.0,
                            step=0.05,
                            value=0.0,
                            scale=2,
                        )
                    with gr.Row():
                        qwen_inpaint_lora_2_in = gr.Dropdown(
                            label="LoRA 2 (optional, z. B. 8-Step Turbo)",
                            choices=initial_loras,
                            value="None",
                            scale=3,
                        )
                        qwen_inpaint_strength_2_in = gr.Slider(
                            label="Stärke 2",
                            minimum=0.0,
                            maximum=2.0,
                            step=0.05,
                            value=1.0,
                            scale=2,
                        )
                    qwen_inpaint_denoise_in = gr.Slider(
                        label="Denoising Strength",
                        info="0.35–0.50 behält Falten & Konturen (Original-Schatten, BH-Konturen und Stofffalten bleiben physisch erhalten).",
                        minimum=0.20,
                        maximum=1.0,
                        step=0.01,
                        value=QWEN_INPAINT_DEFAULT_DENOISE,
                    )
                    with gr.Row():
                        qwen_inpaint_mask_blur_in = gr.Slider(
                            label="Mask Blur (px)",
                            info="Weicher Übergang (Feathering) zum 100 % unberührten Originalfoto (Standard 18 px).",
                            minimum=0,
                            maximum=32,
                            step=1,
                            value=QWEN_INPAINT_DEFAULT_MASK_BLUR,
                        )
                        qwen_inpaint_mask_grow_in = gr.Slider(
                            label="Mask Grow (px)",
                            info="Erweitert die Pinselmaske um N Pixel vor dem Weichzeichnen (Standard 6 px).",
                            minimum=0,
                            maximum=24,
                            step=1,
                            value=QWEN_INPAINT_DEFAULT_MASK_GROW,
                        )
                    qwen_inpaint_grain_in = gr.Slider(
                        label="Haut-Korn (Grain)",
                        info="Leichtes Sensor-Korn (ImageAddNoise) nur auf der generierten Fläche vor dem Stitch-Back gegen Plastik-Haut (0.00 = aus/Bypass, 0.03 = Anatomie-Standard).",
                        minimum=0.0,
                        maximum=0.15,
                        step=0.01,
                        value=QWEN_INPAINT_DEFAULT_GRAIN,
                    )
                    with gr.Row():
                        qwen_inpaint_steps_in = gr.Slider(
                            label="Steps",
                            minimum=4,
                            maximum=50,
                            step=1,
                            value=QWEN_DEFAULT_STEPS,
                        )
                        qwen_inpaint_cfg_in = gr.Slider(
                            label="CFG",
                            minimum=1.0,
                            maximum=10.0,
                            step=0.5,
                            value=QWEN_DEFAULT_CFG,
                        )
                        qwen_inpaint_seed_in = gr.Number(
                            label="Seed (-1 = Zufall)",
                            value=-1,
                            precision=0,
                        )
                    qwen_inpaint_num_generations_in = gr.Slider(
                        label="Anzahl Generierungen",
                        info="Erzeugt N Varianten nacheinander (VRAM-sicher) in der Galerie.",
                        minimum=1,
                        maximum=MAX_GENERATIONS,
                        step=1,
                        value=1,
                    )
                    with gr.Accordion(
                        "Erweitert (Sampler, CFGNorm, Negativ-Prompt, Auflösung)",
                        open=False,
                    ):
                        with gr.Row():
                            qwen_inpaint_sampler_in = gr.Dropdown(
                                label="Sampler",
                                choices=QWEN_SAMPLER_CHOICES,
                                value=QWEN_DEFAULT_SAMPLER,
                            )
                            qwen_inpaint_scheduler_in = gr.Dropdown(
                                label="Scheduler",
                                choices=QWEN_SCHEDULER_CHOICES,
                                value=QWEN_DEFAULT_SCHEDULER,
                            )
                            qwen_inpaint_cfg_norm_in = gr.Slider(
                                label="CFGNorm Stärke",
                                minimum=0.0,
                                maximum=2.0,
                                step=0.05,
                                value=QWEN_DEFAULT_CFG_NORM,
                            )
                        qwen_inpaint_neg_prompt_in = gr.Textbox(
                            label="Negativ-Prompt (aktiv ab CFG > 1.0)",
                            lines=2,
                            value=QWEN_REALISM_NEG_DEFAULT,
                            placeholder=QWEN_REALISM_NEG_DEFAULT,
                        )
                        with gr.Row():
                            qwen_inpaint_resolution_in = gr.Dropdown(
                                label="Arbeits-Auflösung (Pixelbudget)",
                                info="0 = Originalgröße (auf 32er-Vielfaches gerundet). Stitch-Back skaliert immer exakt auf Originalgröße.",
                                choices=[0, 1024, 1280, 1536, 2048],
                                value=QWEN_DEFAULT_RESOLUTION,
                            )
                            qwen_inpaint_cache_dtype_in = gr.Dropdown(
                                label="KV-Cache Präzision",
                                choices=["default", "int8", "int4"],
                                value="default",
                            )
                    with gr.Row():
                        qwen_inpaint_run_btn = gr.Button(
                            "Inpaint generieren (Kontur & Falten)",
                            variant="primary",
                            scale=3,
                        )
                        qwen_inpaint_cancel_btn = gr.Button(
                            "Abbrechen",
                            variant="stop",
                            scale=1,
                        )

            with gr.Column(scale=1):
                result_out = gr.Gallery(
                    label="Ergebnisse (Qwen-Image-2.1)",
                    columns=2,
                    object_fit="contain",
                    allow_preview=True,
                    height=560,
                    visible=True,
                )
                send_to_wan_btn = gr.Button(
                    "Letztes Qwen-Bild → Wan 2.2 I2V übernehmen",
                    variant="secondary",
                    visible=True,
                )
                video_out = gr.Video(
                    label="Generiertes Video (Wan 2.2 I2V 14B – H.264 MP4)",
                    height=560,
                    visible=False,
                )
                status_out = gr.Textbox(
                    label="Status / Fehler",
                    lines=6,
                    interactive=False,
                )

        model_select.change(
            fn=on_model_change,
            inputs=[model_select, active_model_state],
            outputs=[
                qwen_panel,
                wan_panel,
                qwen_inpaint_panel,
                result_out,
                send_to_wan_btn,
                video_out,
                active_model_state,
                status_out,
            ],
        )
        free_vram_btn.click(
            fn=on_manual_free_vram,
            inputs=[],
            outputs=[status_out],
            queue=False,
        )
        qwen_unet_in.change(
            fn=on_qwen_unet_change,
            inputs=[qwen_unet_in],
            outputs=[status_out],
        )
        qwen_inpaint_unet_in.change(
            fn=on_qwen_unet_change,
            inputs=[qwen_inpaint_unet_in],
            outputs=[status_out],
        )
        qwen_refresh_btn.click(
            fn=refresh_qwen_loras,
            inputs=[qwen_lora_1_in, qwen_lora_2_in],
            outputs=[qwen_lora_1_in, qwen_lora_2_in],
        )
        qwen_inpaint_refresh_btn.click(
            fn=refresh_qwen_loras,
            inputs=[qwen_inpaint_lora_1_in, qwen_inpaint_lora_2_in],
            outputs=[qwen_inpaint_lora_1_in, qwen_inpaint_lora_2_in],
        )
        wan_slot_components = [
            wan_lora_high_1_in,
            wan_strength_high_1_in,
            wan_lora_high_2_in,
            wan_strength_high_2_in,
            wan_lora_high_3_in,
            wan_strength_high_3_in,
            wan_lora_low_1_in,
            wan_strength_low_1_in,
            wan_lora_low_2_in,
            wan_strength_low_2_in,
            wan_lora_low_3_in,
            wan_strength_low_3_in,
        ]
        wan_dropdown_components = [
            wan_lora_high_1_in,
            wan_lora_high_2_in,
            wan_lora_high_3_in,
            wan_lora_low_1_in,
            wan_lora_low_2_in,
            wan_lora_low_3_in,
        ]
        wan_refresh_btn.click(
            fn=refresh_wan_loras,
            inputs=wan_dropdown_components,
            outputs=wan_dropdown_components,
        )
        wan_preset_in.change(
            fn=apply_wan_preset,
            inputs=[wan_preset_in],
            outputs=[
                *wan_slot_components,
                wan_lightning_low_strength_in,
                wan_trigger_info_md,
                status_out,
            ],
        )
        for comp in wan_slot_components:
            comp.change(
                fn=format_wan_trigger_info,
                inputs=wan_slot_components,
                outputs=[wan_trigger_info_md],
            )
        qwen_preset_outputs = [
            qwen_lora_1_in,
            qwen_strength_1_in,
            qwen_lora_2_in,
            qwen_strength_2_in,
            qwen_steps_in,
            qwen_cfg_in,
            qwen_sampler_in,
            qwen_scheduler_in,
            qwen_cfg_norm_in,
            qwen_realism_in,
            qwen_neg_prompt_in,
            qwen_resolution_in,
            status_out,
        ]
        qwen_preset_turbo_btn.click(
            fn=lambda: apply_qwen_preset("turbo"),
            inputs=[],
            outputs=qwen_preset_outputs,
        )
        qwen_preset_quality_btn.click(
            fn=lambda: apply_qwen_preset("quality"),
            inputs=[],
            outputs=qwen_preset_outputs,
        )
        qwen_run_btn.click(
            fn=run_qwen_edit,
            inputs=[
                qwen_unet_in,
                qwen_realism_in,
                qwen_image_in,
                qwen_ref_image_in,
                qwen_prompt_in,
                qwen_neg_prompt_in,
                qwen_lora_1_in,
                qwen_strength_1_in,
                qwen_lora_2_in,
                qwen_strength_2_in,
                qwen_steps_in,
                qwen_cfg_in,
                qwen_sampler_in,
                qwen_scheduler_in,
                qwen_cfg_norm_in,
                qwen_seed_in,
                qwen_num_generations_in,
                qwen_resolution_in,
                qwen_cache_dtype_in,
                session_id_state,
            ],
            outputs=[result_out, last_qwen_image_state, status_out],
        )
        qwen_cancel_btn.click(
            fn=request_cancel,
            inputs=[session_id_state],
            outputs=[status_out],
            queue=False,
        )
        qwen_inpaint_preset_outputs = [
            qwen_inpaint_denoise_in,
            qwen_inpaint_mask_blur_in,
            qwen_inpaint_mask_grow_in,
            qwen_inpaint_lora_1_in,
            qwen_inpaint_strength_1_in,
            qwen_inpaint_lora_2_in,
            qwen_inpaint_strength_2_in,
            qwen_inpaint_grain_in,
            qwen_inpaint_steps_in,
            qwen_inpaint_cfg_in,
            qwen_inpaint_sampler_in,
            qwen_inpaint_scheduler_in,
            qwen_inpaint_cfg_norm_in,
            qwen_inpaint_realism_in,
            qwen_inpaint_resolution_in,
            qwen_inpaint_prompt_in,
            qwen_inpaint_neg_prompt_in,
            status_out,
        ]
        qwen_inpaint_preset_clothes_btn.click(
            fn=lambda: apply_qwen_inpaint_preset(QWEN_INPAINT_PRESET_CLOTHES),
            inputs=[],
            outputs=qwen_inpaint_preset_outputs,
        )
        qwen_inpaint_preset_anatomy_btn.click(
            fn=lambda: apply_qwen_inpaint_preset(QWEN_INPAINT_PRESET_ANATOMY),
            inputs=[],
            outputs=qwen_inpaint_preset_outputs,
        )
        qwen_inpaint_preset_sheer_btn.click(
            fn=lambda: apply_qwen_inpaint_preset(QWEN_INPAINT_PRESET_SHEER),
            inputs=[],
            outputs=qwen_inpaint_preset_outputs,
        )
        qwen_inpaint_preset_sheer_pass2_btn.click(
            fn=lambda: apply_qwen_inpaint_preset(QWEN_INPAINT_PRESET_SHEER_PASS2),
            inputs=[],
            outputs=qwen_inpaint_preset_outputs,
        )
        qwen_inpaint_run_btn.click(
            fn=run_qwen_contour_inpaint,
            inputs=[
                qwen_inpaint_unet_in,
                qwen_inpaint_realism_in,
                qwen_inpaint_editor_in,
                qwen_inpaint_mask_override_in,
                qwen_inpaint_prompt_in,
                qwen_inpaint_neg_prompt_in,
                qwen_inpaint_lora_1_in,
                qwen_inpaint_strength_1_in,
                qwen_inpaint_lora_2_in,
                qwen_inpaint_strength_2_in,
                qwen_inpaint_denoise_in,
                qwen_inpaint_mask_blur_in,
                qwen_inpaint_mask_grow_in,
                qwen_inpaint_grain_in,
                qwen_inpaint_steps_in,
                qwen_inpaint_cfg_in,
                qwen_inpaint_sampler_in,
                qwen_inpaint_scheduler_in,
                qwen_inpaint_cfg_norm_in,
                qwen_inpaint_seed_in,
                qwen_inpaint_num_generations_in,
                qwen_inpaint_resolution_in,
                qwen_inpaint_cache_dtype_in,
                session_id_state,
            ],
            outputs=[result_out, last_qwen_image_state, status_out],
        )
        qwen_inpaint_cancel_btn.click(
            fn=request_cancel,
            inputs=[session_id_state],
            outputs=[status_out],
            queue=False,
        )
        send_to_wan_btn.click(
            fn=send_qwen_image_to_wan,
            inputs=[last_qwen_image_state],
            outputs=[
                model_select,
                wan_image_in,
                qwen_panel,
                wan_panel,
                qwen_inpaint_panel,
                result_out,
                send_to_wan_btn,
                video_out,
                active_model_state,
                status_out,
            ],
        )
        wan_run_btn.click(
            fn=run_wan_i2v,
            inputs=[
                wan_image_in,
                wan_prompt_in,
                wan_neg_prompt_in,
                wan_mode_in,
                wan_duration_in,
                wan_resolution_in,
                wan_seed_in,
                wan_shift_in,
                wan_lightning_low_strength_in,
                *wan_slot_components,
                session_id_state,
            ],
            outputs=[video_out, status_out],
        )

    return demo


if __name__ == "__main__":
    app = build_ui()
    app.launch(server_name=GRADIO_HOST, server_port=GRADIO_PORT)

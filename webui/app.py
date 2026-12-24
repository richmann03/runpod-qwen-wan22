"""Gradio WebUI for Qwen-Image-2.1 (Image Edit/T2I) and MiniMax H3 · 10Eros-Max (Image-to-Video + Audio) via ComfyUI API."""

from __future__ import annotations

import base64
import binascii
import copy
import gc
import hashlib
import html
import inspect
import json
import math
import os
import random
import re
import shutil
import socket
import ssl
import struct
import tempfile
import threading
import time
import urllib.parse
import uuid
import zipfile
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from typing import Any

import gradio as gr
import requests
from PIL import Image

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
GRADIO_TEMP_DIR = Path(
    os.environ.get("GRADIO_TEMP_DIR", tempfile.gettempdir())
)
OUTPUT_DIR = Path(os.environ.get("COMFYUI_OUTPUT_DIR", "/workspace/output"))
GRADIO_HOST = os.environ.get("GRADIO_HOST", "0.0.0.0")
GRADIO_PORT = int(os.environ.get("GRADIO_PORT", "7860"))
GENERATION_TIMEOUT_S = float(os.environ.get("GENERATION_TIMEOUT_S", "2400"))
STUDIO_SYNC_INTERVAL_S = 1.5
QWEN_MASK_SYNC_BTN_ID = "qwen-mask-sync-btn"
OUTPUT_VIEWER_HOST_ID = "output-zoom-viewer-host"
OUTPUT_VIEWER_SRC_IMG_ID = "viewer-src-img"
OUTPUT_VIEWER_PREV_BTN_ID = "viewer-prev-btn"
OUTPUT_VIEWER_NEXT_BTN_ID = "viewer-next-btn"
OUTPUT_VIEWER_DELETE_EXEC_BTN_ID = "viewer-delete-exec-btn"
OUTPUT_VIEWER_FS_ENTER_LABEL = "⛶ Vollbild"
OUTPUT_VIEWER_FS_EXIT_LABEL = "✕ Vollbild (Esc)"


def _default_ui_state_dir() -> Path:
    """Resolve persistent single-session state directory without assuming /workspace exists."""
    env_val = (os.environ.get("UI_STATE_DIR") or "").strip()
    if env_val:
        return Path(env_val)
    if OUTPUT_DIR.parent.is_dir():
        return OUTPUT_DIR.parent / ".ui_state"
    return GRADIO_TEMP_DIR / "ui_state"


UI_STATE_DIR = _default_ui_state_dir()

MODEL_QWEN = "Qwen-Image-2.1 (Bild-Edit / T2I)"
MODEL_H3 = "MiniMax H3 · 10Eros-Max (Bild → Video + Ton)"

LORA_EXTENSIONS = {".safetensors", ".pt", ".ckpt"}
OUTPUT_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
OUTPUT_VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov", ".gif"}
VIEWER_LIMIT_CHOICES: list[Any] = [24, 50, 100, 200, "Alle"]
MAX_GENERATIONS = 8

# --- Qwen-Image-2.1 constants ---
QWEN_UNET_BF16 = "qwen_image_2.1_bf16.safetensors"
QWEN_UNET_INT8 = "qwen_image_2.1_int8_convrot.safetensors"
QWEN_DEFAULT_LORA = "chatrlabs-omni-lora-v0.1-bf16.safetensors"
QWEN_TURBO_LORA = "chatrlabs-omni-turbo-8step-fp32.safetensors"
QWEN_DEFAULT_STEPS = 35
QWEN_DEFAULT_CFG = 3.5
QWEN_DEFAULT_CFG_NORM = 1.0
QWEN_DEFAULT_DENOISE = 1.0
QWEN_DEFAULT_RESOLUTION = 0
QWEN_DEFAULT_SAMPLER = "res_multistep"
QWEN_DEFAULT_SCHEDULER = "beta"
QWEN_TURBO_STEPS = 8
QWEN_TURBO_CFG = 1.0
QWEN_TURBO_SAMPLER = "euler"
QWEN_TURBO_SCHEDULER = "simple"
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
QWEN_TURBONU_PROMPT = (
    "replace the clothing on the person in <image1> with a natural bare female body in the exact pose and camera angle of original, "
    "keeping realistic unenhanced proportions, natural gravity, subtle skin folds and authentic skin texture. "
    "Match the exact skin tone, ambient room lighting, shadows and camera noise of all visible skin areas in original. "
    "Keep face, hair, limbs and background of original unchanged. "
    "Adjust the fit of the top so the chest appears natural and relaxed, with medium-sized, soft breasts resting lower without any push-up support, showing a natural downward slope."
)
QWEN_NACKTSCANNER_PROMPT = (
    "Keep the exact loose shirt fit, large fabric folds, pose and background from image 1, "
    "changing the shirt into a thin, semi-sheer lightweight fabric. "
    "Show the bra cups, straps and fabric texture clearly underneath along with the natural contours "
    "and soft skin tone of the breasts inside the bra showing through the sheer material, "
    "matching the ambient lighting and shadows of image 1."
)
QWEN_BREAST_SAG_PROMPT = (
    "Reshape the breasts to be softer, less firm and hanging lower naturally "
    "with gravity along the torso, with a relaxed downward slope and natural soft contour, "
    "keeping the exact skin tone, lighting, shadows and surrounding body from image 1."
)
QWEN_TRANSBIKINI_PROMPT = (
    "Dress the person in image 1 in a fitted two-piece tranclucent bra and tanga, "
    "deriving her exact pose, body contours, proportions and the placement and impression lines of the bra/chest contours from image 1. "
    "Shape the bikini cups and straps naturally around the underlying chest contours and subtle imprint lines visible in image 1, "
    "with realistic fabric tension and natural skin contact where the straps and edges meet the body. "
    "Match the exact skin tone, fine pores, ambient lighting, shadows and camera grain of image 1, "
    "while keeping her face, hair, unmasked body parts and background unchanged."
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
QWEN_NODE_SCALE_WORK = "13"
QWEN_NODE_VAE_ENCODE = "14"
QWEN_NODE_SCALE_REF = "15"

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

# --- Qwen-Image-2.1 Inpainting (Prompt Auto-Mask & Manual) constants ---
QWEN_MODE_STANDARD = "Standard (Vollbild-Edit / T2I)"
QWEN_MODE_INPAINT_PROMPT = "Inpainting per Prompt (Auto-Maske: Florence-2 + SAM2)"
QWEN_MODE_INPAINT_MANUAL = "Manuelles Inpainting (Pinsel / Masken-Upload)"
QWEN_MODE_CHOICES = [
    QWEN_MODE_STANDARD,
    QWEN_MODE_INPAINT_PROMPT,
    QWEN_MODE_INPAINT_MANUAL,
]
QWEN_DEFAULT_MASK_PROMPT = "clothing"
QWEN_DEFAULT_MASK_BLUR = 16
QWEN_DEFAULT_MASK_GROW = 8
QWEN_EDITOR_MAX_SIDE = 1024
QWEN_EDITOR_FS_ENTER_LABEL = "⛶ Vollbildmodus"
QWEN_EDITOR_FS_EXIT_LABEL = "✕ Vollbild beenden (Esc)"
QWEN_MASK_PAINTER_HOST_ID = "qwen-mask-painter-host"
QWEN_FLORENCE_MODEL = "microsoft/Florence-2-large"
QWEN_SAM2_MODEL = "sam2.1_hiera_base_plus.safetensors"

CUSTOM_CSS = """
.qwen-hidden-bridge { display: none !important; }
#qwen-mask-sync-btn { display: none !important; }
#qwen-mask-painter-host { padding: 0 !important; min-height: 0 !important; }
html.qmp-fs-open, body.qmp-fs-open { overflow: hidden !important; }
.studio-header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
  padding: 10px 14px; border-radius: 12px; border: 1px solid var(--border-color-primary, #334155);
  background: var(--block-background-fill, rgba(30,41,59,0.55)); margin-bottom: 6px; }
.studio-header-main { display: flex; flex-direction: column; gap: 2px; min-width: 0; }
.studio-header-title { font-size: 1.2rem; font-weight: 700; line-height: 1.25; }
.studio-header-meta { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.studio-header-badge { display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px; border-radius: 999px;
  font-size: 0.78rem; font-weight: 600; background: rgba(34,197,94,0.14); color: #4ade80;
  border: 1px solid rgba(34,197,94,0.35); white-space: nowrap; }
.studio-wakelock-btn { padding: 5px 11px; border-radius: 8px; border: 1px solid var(--border-color-primary, #475569);
  background: var(--button-secondary-background-fill, #1f2937); color: inherit; cursor: pointer;
  font-size: 0.82rem; font-weight: 600; line-height: 1.2; white-space: nowrap; }
.studio-wakelock-btn.wl-active { border-color: rgba(245,158,11,0.7); background: rgba(245,158,11,0.18); color: #fbbf24; }
.studio-topbar { align-items: stretch !important; gap: 8px !important; }
.studio-section-title { margin: 8px 0 4px 0 !important; font-size: 1.0rem !important; font-weight: 700 !important; }
.studio-preset-grid { display: grid !important; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)) !important; gap: 6px !important; }
.studio-preset-grid > * { min-width: 0 !important; width: 100% !important; }
.studio-preset-grid button { width: 100% !important; min-height: 40px !important; white-space: normal !important;
  line-height: 1.2 !important; padding: 6px 8px !important; font-size: 0.86rem !important; }
.prose table { display: block; overflow-x: auto; max-width: 100%; }
.qmp-root { display: flex; flex-direction: column; gap: 8px; width: 100%; box-sizing: border-box;
  font-family: var(--font, ui-sans-serif, system-ui, sans-serif); color: var(--body-text-color, #e5e7eb); }
.qmp-toolbar { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
.qmp-btn { padding: 6px 12px; border-radius: 8px; border: 1px solid var(--border-color-primary, #475569);
  background: var(--button-secondary-background-fill, #1f2937); color: inherit; cursor: pointer; font-size: 0.9rem; line-height: 1.2; }
.qmp-btn:hover { filter: brightness(1.15); }
.qmp-btn.qmp-active { outline: 2px solid var(--color-accent, #f97316); }
.qmp-primary { background: var(--button-primary-background-fill, #f97316); color: var(--button-primary-text-color, #fff); border-color: transparent; }
.qmp-size { display: flex; align-items: center; gap: 6px; font-size: 0.9rem; }
.qmp-size-input { width: 140px; }
.qmp-zoom { display: flex; align-items: center; gap: 4px; }
.qmp-zoom-val { min-width: 56px; text-align: center; font-variant-numeric: tabular-nums; }
.qmp-colors { display: flex; gap: 4px; }
.qmp-swatch { width: 24px; height: 24px; border-radius: 50%; border: 2px solid rgba(0,0,0,0.4); cursor: pointer; padding: 0; }
.qmp-swatch.qmp-active { outline: 2px solid var(--color-accent, #f97316); outline-offset: 1px; }
.qmp-hint { display: none; font-size: 0.85rem; opacity: 0.85; }
.qmp-stage { position: relative; width: 100%; height: 500px; border-radius: 8px; overflow: hidden;
  background: repeating-conic-gradient(#2a2f3a 0% 25%, #232733 0% 50%) 50% / 24px 24px; }
.qmp-view { position: absolute; inset: 0; width: 100%; height: 100%; display: block; touch-action: none; cursor: crosshair; }
.qmp-view.qmp-pan-ready { cursor: grab; }
.qmp-view.qmp-panning { cursor: grabbing; }
.qmp-empty { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; text-align: center;
  padding: 16px; pointer-events: none; opacity: 0.8; }
.qmp-root.qmp-fullscreen { position: fixed; inset: 0; z-index: 2147483000; width: 100vw; height: 100dvh;
  padding: 12px 16px; background: var(--background-fill-primary, #0b0f19); }
.qmp-root.qmp-fullscreen .qmp-hint { display: block; }
.qmp-root.qmp-fullscreen .qmp-stage { flex: 1 1 auto; height: auto; min-height: 0; }
.ozv-src-bridge { position: fixed !important; left: -99999px !important; top: 0 !important; width: 1px !important;
  height: 1px !important; opacity: 0 !important; pointer-events: none !important; overflow: hidden !important; }
#viewer-gallery { display: flex !important; flex-direction: column !important; }
#viewer-gallery .grid-wrap, #viewer-gallery [class*="grid-wrap"] {
  overflow-y: auto !important; overflow-x: hidden !important; max-height: 600px !important; min-height: 220px !important;
  -webkit-overflow-scrolling: touch; overscroll-behavior: contain; scrollbar-gutter: stable; padding-right: 4px; }
#viewer-gallery .grid-container { overflow: visible !important; height: auto !important; }
#viewer-gallery .thumbnail-item.ozv-thumb-active, #viewer-gallery button.thumbnail-item.ozv-thumb-active {
  outline: 3px solid var(--color-accent, #f97316) !important; outline-offset: -2px !important;
  box-shadow: 0 0 0 2px rgba(249,115,22,0.35) !important; }
#output-zoom-viewer-host { padding: 0 !important; min-height: 0 !important; }
html.ozv-fs-open, body.ozv-fs-open { overflow: hidden !important; }
.ozv-root { display: flex; flex-direction: column; gap: 6px; width: 100%; box-sizing: border-box;
  font-family: var(--font, ui-sans-serif, system-ui, sans-serif); color: var(--body-text-color, #e5e7eb); }
.ozv-toolbar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 6px; }
.ozv-group { display: flex; align-items: center; gap: 4px; flex-wrap: nowrap; }
.ozv-btn { display: inline-flex; align-items: center; justify-content: center; gap: 4px; padding: 6px 10px;
  border-radius: 8px; border: 1px solid var(--border-color-primary, #475569);
  background: var(--button-secondary-background-fill, #1f2937); color: inherit; cursor: pointer;
  font-size: 0.88rem; line-height: 1.2; text-decoration: none; user-select: none; white-space: nowrap; }
.ozv-btn:hover:not(:disabled) { filter: brightness(1.15); }
.ozv-btn:disabled, .ozv-btn[aria-disabled="true"] { opacity: 0.42; cursor: not-allowed; pointer-events: none; }
.ozv-counter { min-width: 56px; text-align: center; font-size: 0.86rem; font-variant-numeric: tabular-nums;
  padding: 0 4px; opacity: 0.92; }
.ozv-zoom-val { min-width: 54px; text-align: center; font-variant-numeric: tabular-nums; }
.ozv-primary { background: var(--button-primary-background-fill, #f97316);
  color: var(--button-primary-text-color, #fff); border-color: transparent; }
.ozv-danger { border-color: rgba(239,68,68,0.55); color: #fca5a5; }
.ozv-danger.ozv-armed { background: #dc2626; border-color: #ef4444; color: #fff; font-weight: 700; }
.ozv-download { color: inherit; }
.ozv-stage { position: relative; width: 100%; height: 480px; border-radius: 8px; overflow: hidden;
  border: 1px solid var(--border-color-primary, #334155);
  background: repeating-conic-gradient(#1f2430 0% 25%, #181c26 0% 50%) 50% / 24px 24px;
  user-select: none; -webkit-user-select: none; touch-action: pan-y; }
.ozv-stage.ozv-zoomed { touch-action: none; }
.ozv-stage.ozv-can-pan { cursor: grab; }
.ozv-stage.ozv-panning { cursor: grabbing; touch-action: none; }
.ozv-img { position: absolute; top: 0; left: 0; transform-origin: 0 0; max-width: none !important;
  max-height: none !important; will-change: transform; pointer-events: none;
  user-select: none; -webkit-user-drag: none; display: none; }
.ozv-empty { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
  text-align: center; padding: 18px; pointer-events: none; opacity: 0.78; font-size: 0.92rem; }
.ozv-nav-edge { position: absolute; top: 50%; transform: translateY(-50%); z-index: 4;
  width: 38px; height: 64px; border-radius: 8px; border: 1px solid rgba(255,255,255,0.18);
  background: rgba(15,23,42,0.52); color: #f8fafc; font-size: 1.25rem; cursor: pointer;
  display: flex; align-items: center; justify-content: center; backdrop-filter: blur(4px); }
.ozv-nav-edge:hover:not(:disabled) { background: rgba(15,23,42,0.82); }
.ozv-nav-edge:disabled { opacity: 0.2; cursor: not-allowed; }
.ozv-nav-prev { left: 8px; }
.ozv-nav-next { right: 8px; }
.ozv-scroll-x, .ozv-scroll-y { position: absolute; pointer-events: none; z-index: 3; display: none;
  border-radius: 999px; background: rgba(15,23,42,0.45); }
.ozv-scroll-x { left: 10px; right: 10px; bottom: 5px; height: 5px; }
.ozv-scroll-y { top: 10px; bottom: 10px; right: 5px; width: 5px; }
.ozv-scroll-thumb { position: absolute; border-radius: 999px; background: rgba(248,250,252,0.68); }
.ozv-scroll-x .ozv-scroll-thumb { top: 0; bottom: 0; left: 0; width: 30%; }
.ozv-scroll-y .ozv-scroll-thumb { left: 0; right: 0; top: 0; height: 30%; }
.ozv-caption { display: none; font-size: 0.86rem; opacity: 0.9; text-align: center;
  padding: 4px 8px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.ozv-root.ozv-fullscreen { position: fixed; inset: 0; z-index: 2147483001; width: 100vw; height: 100dvh;
  padding: 12px 16px; background: rgba(9, 13, 22, 0.97); }
.ozv-root.ozv-fullscreen .ozv-stage { flex: 1 1 auto; height: auto; min-height: 0; touch-action: none; }
.ozv-root.ozv-fullscreen .ozv-caption { display: block; }
@media (min-width: 960px) {
  .gradio-container { max-width: 1480px !important; margin: 0 auto !important; }
  #studio-results-col { position: sticky; top: 10px; align-self: flex-start; }
}
@media (max-width: 768px) {
  html, body { overflow-x: hidden; }
  .gradio-container { padding: 8px 10px !important; }
  .studio-header { padding: 8px 10px; }
  .studio-header-title { font-size: 1.05rem; }
  .studio-preset-grid { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; }
  button, .gr-button, input[type="radio"] + span, label.selected { min-height: 44px; }
  input[type="text"], input[type="number"], textarea, select { font-size: 16px !important; }
  .studio-media-in img, .studio-media-out img, .studio-media-out video { max-height: 52vh !important; object-fit: contain !important; }
  .qmp-stage { height: 340px; }
  .qmp-btn { min-height: 38px; padding: 6px 10px; font-size: 0.84rem; }
  .qmp-size-input { width: 110px; }
  #viewer-gallery { height: auto !important; max-height: none !important; }
  #viewer-gallery .grid-wrap, #viewer-gallery [class*="grid-wrap"] { max-height: 46vh !important; }
  #viewer-gallery .grid-container { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; }
  .ozv-stage { height: 48vh; min-height: 280px; }
  .ozv-btn { min-height: 38px; padding: 6px 9px; font-size: 0.84rem; }
  .viewer-action-row button { min-height: 44px; }
}
"""

_QWEN_MASK_PAINTER_BOOTSTRAP = """
(() => {
  if (window.__qwenMaskPainter) { window.__qwenMaskPainter.attach(); return; }
  const HOST_ID = __QMP_HOST_ID__;
  const SYNC_BTN_ID = __QMP_SYNC_BTN_ID__;
  const ENTER = __QMP_ENTER__;
  const EXIT = __QMP_EXIT__;
  const COLORS = [["Rot", "rgb(255,50,50)"], ["Grün", "rgb(50,220,120)"], ["Weiß", "rgb(255,255,255)"]];
  const OVERLAY_ALPHA = 0.55;
  const MAX_UNDO = 15;
  const MIN_ZOOM = 1;
  const MAX_ZOOM = 12;
  const S = { root: null, stage: null, view: null, ctx: null, ro: null, bg: null, mask: null, mctx: null,
    tint: null, tctx: null, tool: "brush", size: 40, color: COLORS[0][1], drawing: false, last: null,
    pointerId: null, undo: [], fullscreen: false, hover: null, hovering: false, raf: 0,
    zoom: 1, panX: 0, panY: 0, panning: false, panStart: null, spaceDown: false,
    touches: new Map(), pinch: null, loadToken: 0, syncTimer: 0,
    fit: { x: 0, y: 0, s: 1, baseS: 1, dpr: 1, w: 1, h: 1 } };

  function findById(id) {
    let h = document.getElementById(id);
    if (!h) { const ga = document.querySelector("gradio-app"); if (ga && ga.shadowRoot) h = ga.shadowRoot.getElementById(id); }
    return h;
  }
  function findHost() {
    return findById(HOST_ID);
  }
  function scheduleSync() {
    if (S.syncTimer) clearTimeout(S.syncTimer);
    S.syncTimer = setTimeout(() => {
      S.syncTimer = 0;
      const elBtn = findById(SYNC_BTN_ID);
      const btn = elBtn ? (elBtn.tagName === "BUTTON" ? elBtn : elBtn.querySelector("button") || elBtn) : null;
      if (btn) btn.click();
    }, 450);
  }
  function el(tag, cls, attrs) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (attrs) for (const k in attrs) e.setAttribute(k, attrs[k]);
    return e;
  }
  function buildRoot() {
    const root = el("div", "qmp-root");
    const bar = el("div", "qmp-toolbar");
    const brushBtn = el("button", "qmp-btn qmp-tool qmp-active", { type: "button", "data-tool": "brush" });
    brushBtn.textContent = "🖌 Pinsel";
    const eraseBtn = el("button", "qmp-btn qmp-tool", { type: "button", "data-tool": "eraser" });
    eraseBtn.textContent = "⌫ Radierer";
    const panBtn = el("button", "qmp-btn qmp-tool", { type: "button", "data-tool": "pan", title: "Bildausschnitt verschieben (oder Rechts-/Mittelklick / Leertaste+Ziehen)" });
    panBtn.textContent = "✋ Verschieben";
    const sizeWrap = el("label", "qmp-size");
    sizeWrap.append("Größe ");
    const size = el("input", "qmp-size-input", { type: "range", min: "4", max: "250", step: "1", value: String(S.size) });
    const sizeVal = el("span", "qmp-size-val");
    sizeVal.textContent = S.size + " px";
    sizeWrap.append(size, sizeVal);
    const colors = el("div", "qmp-colors");
    COLORS.forEach(([name, c], i) => {
      const b = el("button", "qmp-swatch" + (i === 0 ? " qmp-active" : ""), { type: "button", title: "Anzeigefarbe " + name, "data-color": c });
      b.style.background = c;
      colors.append(b);
    });
    const zoomWrap = el("div", "qmp-zoom");
    const zoomOutBtn = el("button", "qmp-btn", { type: "button", "data-action": "zoom-out", title: "Herauszoomen" });
    zoomOutBtn.textContent = "−";
    const zoomResetBtn = el("button", "qmp-btn qmp-zoom-val", { type: "button", "data-action": "zoom-reset", title: "Zoom zurücksetzen (100%)" });
    zoomResetBtn.textContent = "100%";
    const zoomInBtn = el("button", "qmp-btn", { type: "button", "data-action": "zoom-in", title: "Hineinzoomen" });
    zoomInBtn.textContent = "+";
    zoomWrap.append(zoomOutBtn, zoomResetBtn, zoomInBtn);
    const undoBtn = el("button", "qmp-btn", { type: "button", "data-action": "undo" });
    undoBtn.textContent = "↶ Rückgängig";
    const clearBtn = el("button", "qmp-btn", { type: "button", "data-action": "clear" });
    clearBtn.textContent = "✕ Maske leeren";
    const fsBtn = el("button", "qmp-btn qmp-primary", { type: "button", "data-action": "fullscreen" });
    fsBtn.textContent = ENTER;
    bar.append(brushBtn, eraseBtn, panBtn, sizeWrap, colors, zoomWrap, undoBtn, clearBtn, fsBtn);
    const hint = el("div", "qmp-hint");
    hint.textContent = "Vollbild · Esc beendet · Mausrad / + − / 2-Finger-Pinch zoomt & schiebt · Rechtsklick / Leertaste / ✋ verschiebt";
    const stage = el("div", "qmp-stage");
    const view = el("canvas", "qmp-view");
    const empty = el("div", "qmp-empty");
    empty.textContent = "Bitte oben unter ② ein Bild hochladen – es erscheint dann automatisch hier.";
    stage.append(view, empty);
    root.append(bar, hint, stage);
    bar.addEventListener("click", onToolbarClick);
    size.addEventListener("input", () => { S.size = parseInt(size.value, 10) || 40; sizeVal.textContent = S.size + " px"; requestRender(); });
    view.addEventListener("wheel", onWheel, { passive: false });
    view.addEventListener("pointerenter", () => { S.hovering = true; });
    view.addEventListener("pointerdown", onDown);
    view.addEventListener("pointermove", onMove);
    view.addEventListener("pointerup", onUp);
    view.addEventListener("pointercancel", onUp);
    view.addEventListener("pointerleave", () => { S.hovering = false; if (!S.drawing && !S.panning) { S.hover = null; requestRender(); } });
    view.addEventListener("contextmenu", (e) => e.preventDefault());
    return root;
  }
  function syncZoomLabel() {
    const zb = S.root && S.root.querySelector(".qmp-zoom-val");
    if (zb) zb.textContent = Math.round(S.zoom * 100) + "%";
  }
  function syncCursor() {
    if (!S.view) return;
    S.view.classList.toggle("qmp-pan-ready", !S.panning && (S.tool === "pan" || S.spaceDown));
    S.view.classList.toggle("qmp-panning", S.panning);
  }
  function clampPan(w, h) {
    if (!S.bg) { S.panX = 0; S.panY = 0; return; }
    const iw = S.bg.width, ih = S.bg.height;
    const baseS = Math.min(w / iw, h / ih);
    const s = baseS * S.zoom;
    const maxPanX = Math.max(0, (iw * s - w) / (2 * s));
    const maxPanY = Math.max(0, (ih * s - h) / (2 * s));
    S.panX = Math.max(-maxPanX, Math.min(maxPanX, S.panX));
    S.panY = Math.max(-maxPanY, Math.min(maxPanY, S.panY));
  }
  function bindStage() {
    const stage = S.root.querySelector(".qmp-stage");
    if (S.stage !== stage) {
      if (S.ro) S.ro.disconnect();
      S.stage = stage;
      S.view = S.root.querySelector(".qmp-view");
      S.ctx = S.view.getContext("2d");
      S.ro = new ResizeObserver(() => requestRender());
      S.ro.observe(stage);
      syncCursor();
    }
    requestRender();
  }
  function attach() {
    if (!S.root) S.root = buildRoot();
    if (S.fullscreen) { if (!S.root.isConnected) document.body.appendChild(S.root); bindStage(); return; }
    const host = findHost();
    if (!host) return;
    if (S.root.parentNode !== host) host.appendChild(S.root);
    bindStage();
  }
  function requestRender() { if (S.raf) return; S.raf = requestAnimationFrame(render); }
  function render() {
    S.raf = 0;
    const view = S.view, stage = S.stage;
    if (!view || !stage || !stage.isConnected) return;
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.round(stage.clientWidth * dpr));
    const h = Math.max(1, Math.round(stage.clientHeight * dpr));
    if (view.width !== w || view.height !== h) { view.width = w; view.height = h; }
    const ctx = S.ctx;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const empty = S.root.querySelector(".qmp-empty");
    if (empty) empty.style.display = S.bg ? "none" : "flex";
    if (!S.bg) return;
    const iw = S.bg.width, ih = S.bg.height;
    const baseS = Math.min(w / iw, h / ih);
    const s = baseS * S.zoom;
    clampPan(w, h);
    const dw = iw * s, dh = ih * s;
    const x = w / 2 - (iw / 2 - S.panX) * s;
    const y = h / 2 - (ih / 2 - S.panY) * s;
    S.fit = { x, y, s, baseS, dpr, w, h };
    ctx.imageSmoothingEnabled = s < 3;
    ctx.drawImage(S.bg, x, y, dw, dh);
    const t = S.tctx;
    t.globalCompositeOperation = "copy";
    t.drawImage(S.mask, 0, 0);
    t.globalCompositeOperation = "source-in";
    t.fillStyle = S.color;
    t.fillRect(0, 0, iw, ih);
    t.globalCompositeOperation = "source-over";
    ctx.globalAlpha = OVERLAY_ALPHA;
    ctx.drawImage(S.tint, x, y, dw, dh);
    ctx.globalAlpha = 1;
    if (S.hover && !S.panning && !S.spaceDown && S.tool !== "pan") {
      const r = Math.max(1, (S.size / 2) * s);
      const hx = S.hover.x * dpr, hy = S.hover.y * dpr;
      ctx.lineWidth = Math.max(1, dpr);
      ctx.beginPath(); ctx.arc(hx, hy, r, 0, Math.PI * 2); ctx.strokeStyle = "rgba(0,0,0,0.85)"; ctx.stroke();
      ctx.beginPath(); ctx.arc(hx, hy, Math.max(1, r - dpr), 0, Math.PI * 2); ctx.strokeStyle = "rgba(255,255,255,0.9)"; ctx.stroke();
    }
  }
  function zoomAt(factor, cxCss, cyCss) {
    if (!S.bg || !S.view) return;
    const f = S.fit, iw = S.bg.width, ih = S.bg.height;
    const px = cxCss * f.dpr, py = cyCss * f.dpr;
    const imgX = (px - f.x) / f.s, imgY = (py - f.y) / f.s;
    const nextZoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, S.zoom * factor));
    if (nextZoom <= 1.001) {
      S.zoom = 1; S.panX = 0; S.panY = 0;
    } else {
      const newS = f.baseS * nextZoom;
      S.zoom = nextZoom;
      S.panX = (px - f.w / 2) / newS - (imgX - iw / 2);
      S.panY = (py - f.h / 2) / newS - (imgY - ih / 2);
      clampPan(f.w, f.h);
    }
    syncZoomLabel();
    requestRender();
  }
  function resetZoom() {
    S.zoom = 1; S.panX = 0; S.panY = 0;
    syncZoomLabel();
    requestRender();
  }
  function onWheel(e) {
    if (!S.bg) return;
    e.preventDefault();
    const r = S.view.getBoundingClientRect();
    const cx = e.clientX - r.left, cy = e.clientY - r.top;
    const step = e.ctrlKey ? (-e.deltaY * 0.01) : (-Math.sign(e.deltaY) * Math.min(0.25, Math.max(0.12, Math.abs(e.deltaY) / 400)));
    zoomAt(Math.exp(step), cx, cy);
  }
  function toImg(e) {
    const r = S.view.getBoundingClientRect();
    const cx = e.clientX - r.left, cy = e.clientY - r.top, f = S.fit;
    return { cx, cy, x: (cx * f.dpr - f.x) / f.s, y: (cy * f.dpr - f.y) / f.s };
  }
  function stroke(a, b) {
    const m = S.mctx;
    m.save();
    m.globalCompositeOperation = S.tool === "eraser" ? "destination-out" : "source-over";
    m.strokeStyle = "#fff"; m.fillStyle = "#fff"; m.lineWidth = S.size; m.lineCap = "round"; m.lineJoin = "round";
    m.beginPath();
    if (a.x === b.x && a.y === b.y) { m.arc(b.x, b.y, S.size / 2, 0, Math.PI * 2); m.fill(); }
    else { m.moveTo(a.x, a.y); m.lineTo(b.x, b.y); m.stroke(); }
    m.restore();
  }
  function pushUndo() {
    if (!S.mctx) return;
    S.undo.push(S.mctx.getImageData(0, 0, S.mask.width, S.mask.height));
    if (S.undo.length > MAX_UNDO) S.undo.shift();
  }
  function getPinchGeometry() {
    const pts = Array.from(S.touches.values());
    if (pts.length < 2) return null;
    const a = pts[0], b = pts[1];
    return {
      dist: Math.max(1, Math.hypot(b.x - a.x, b.y - a.y)),
      midX: (a.x + b.x) / 2,
      midY: (a.y + b.y) / 2,
    };
  }
  function onDown(e) {
    if (!S.bg || !S.mctx) return;
    if (e.pointerType === "touch") {
      const r = S.view.getBoundingClientRect();
      S.touches.set(e.pointerId, { x: e.clientX - r.left, y: e.clientY - r.top });
      try { S.view.setPointerCapture(e.pointerId); } catch (_) {}
      if (S.touches.size === 2) {
        e.preventDefault();
        if (S.drawing) {
          const d = S.undo.pop();
          if (d && S.mctx) S.mctx.putImageData(d, 0, 0);
          S.drawing = false; S.last = null;
        }
        S.panning = false; S.panStart = null;
        const g = getPinchGeometry();
        if (g) {
          const f = S.fit, iw = S.bg.width, ih = S.bg.height;
          const imgX = (g.midX * f.dpr - f.x) / f.s;
          const imgY = (g.midY * f.dpr - f.y) / f.s;
          S.pinch = { dist: g.dist, zoom: S.zoom, imgX, imgY, iw, ih };
        }
        requestRender();
        return;
      }
      if (S.touches.size > 2) { e.preventDefault(); return; }
    }
    if (S.tool === "pan" || S.spaceDown || (e.pointerType === "mouse" && (e.button === 1 || e.button === 2))) {
      e.preventDefault();
      try { S.view.setPointerCapture(e.pointerId); } catch (_) {}
      S.panning = true; S.pointerId = e.pointerId;
      S.panStart = { clientX: e.clientX, clientY: e.clientY, panX: S.panX, panY: S.panY };
      syncCursor();
      requestRender();
      return;
    }
    if (e.pointerType === "mouse" && e.button !== 0) return;
    e.preventDefault();
    try { S.view.setPointerCapture(e.pointerId); } catch (_) {}
    pushUndo();
    S.drawing = true; S.pointerId = e.pointerId;
    const p = toImg(e);
    S.last = p; stroke(p, p);
    S.hover = { x: p.cx, y: p.cy };
    requestRender();
  }
  function onMove(e) {
    if (!S.view) return;
    if (e.pointerType === "touch" && S.touches.has(e.pointerId)) {
      const r = S.view.getBoundingClientRect();
      S.touches.set(e.pointerId, { x: e.clientX - r.left, y: e.clientY - r.top });
      if (S.touches.size >= 2 && S.pinch && S.bg) {
        e.preventDefault();
        const g = getPinchGeometry();
        if (g) {
          const f = S.fit;
          const nextZoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, S.pinch.zoom * (g.dist / S.pinch.dist)));
          if (nextZoom <= 1.001) {
            S.zoom = 1; S.panX = 0; S.panY = 0;
          } else {
            const newS = f.baseS * nextZoom;
            S.zoom = nextZoom;
            S.panX = (g.midX * f.dpr - f.w / 2) / newS - (S.pinch.imgX - S.pinch.iw / 2);
            S.panY = (g.midY * f.dpr - f.h / 2) / newS - (S.pinch.imgY - S.pinch.ih / 2);
            clampPan(f.w, f.h);
          }
          syncZoomLabel();
          requestRender();
        }
        return;
      }
      if (S.pinch) return;
    }
    const p = toImg(e);
    S.hover = { x: p.cx, y: p.cy };
    if (S.panning && e.pointerId === S.pointerId && S.panStart) {
      const dx = e.clientX - S.panStart.clientX;
      const dy = e.clientY - S.panStart.clientY;
      S.panX = S.panStart.panX + (dx * S.fit.dpr) / S.fit.s;
      S.panY = S.panStart.panY + (dy * S.fit.dpr) / S.fit.s;
      clampPan(S.fit.w, S.fit.h);
      requestRender();
      return;
    }
    if (S.drawing && e.pointerId === S.pointerId && S.mctx) {
      let evs = (e.getCoalescedEvents && e.getCoalescedEvents()) || [];
      if (!evs.length) evs = [e];
      for (const ce of evs) { const q = toImg(ce); stroke(S.last, q); S.last = q; }
    }
    requestRender();
  }
  function onUp(e) {
    if (e.pointerType === "touch") {
      S.touches.delete(e.pointerId);
      if (S.touches.size < 2) S.pinch = null;
    }
    if (S.panning && e.pointerId === S.pointerId) {
      S.panning = false; S.panStart = null;
      try { S.view.releasePointerCapture(e.pointerId); } catch (_) {}
      syncCursor();
      requestRender();
      return;
    }
    const wasDrawing = S.drawing && e.pointerId === S.pointerId;
    if (wasDrawing) {
      S.drawing = false; S.last = null;
      try { S.view.releasePointerCapture(e.pointerId); } catch (_) {}
      if (!S.pinch) scheduleSync();
    }
    syncCursor();
    requestRender();
  }
  function onToolbarClick(ev) {
    const btn = ev.target.closest("button");
    if (!btn) return;
    if (btn.dataset.tool) {
      S.tool = btn.dataset.tool;
      S.root.querySelectorAll(".qmp-tool").forEach((b) => b.classList.toggle("qmp-active", b === btn));
      syncCursor();
      requestRender();
      return;
    }
    if (btn.dataset.color) {
      S.color = btn.dataset.color;
      S.root.querySelectorAll(".qmp-swatch").forEach((b) => b.classList.toggle("qmp-active", b === btn));
      requestRender();
      return;
    }
    const a = btn.dataset.action;
    if (a === "zoom-in") { if (S.stage) zoomAt(1.35, S.stage.clientWidth / 2, S.stage.clientHeight / 2); }
    else if (a === "zoom-out") { if (S.stage) zoomAt(1 / 1.35, S.stage.clientWidth / 2, S.stage.clientHeight / 2); }
    else if (a === "zoom-reset") { resetZoom(); }
    else if (a === "undo") { const d = S.undo.pop(); if (d && S.mctx) { S.mctx.putImageData(d, 0, 0); scheduleSync(); } requestRender(); }
    else if (a === "clear") { if (S.mctx) { pushUndo(); S.mctx.clearRect(0, 0, S.mask.width, S.mask.height); scheduleSync(); } requestRender(); }
    else if (a === "fullscreen") { setFullscreen(!S.fullscreen); }
  }
  function setFullscreen(on) {
    if (!S.root) attach();
    if (!S.root) return;
    S.fullscreen = !!on;
    if (S.fullscreen) { document.body.appendChild(S.root); }
    else { const host = findHost(); if (host) host.appendChild(S.root); }
    S.root.classList.toggle("qmp-fullscreen", S.fullscreen);
    document.documentElement.classList.toggle("qmp-fs-open", S.fullscreen);
    document.body.classList.toggle("qmp-fs-open", S.fullscreen);
    const fb = S.root.querySelector('[data-action="fullscreen"]');
    if (fb) fb.textContent = S.fullscreen ? EXIT : ENTER;
    bindStage();
  }
  function setBackgroundAndMask(dataUrl, maskDataUrl) {
    attach();
    const tok = ++S.loadToken;
    S.zoom = 1; S.panX = 0; S.panY = 0; S.touches.clear(); S.pinch = null;
    syncZoomLabel();
    if (!dataUrl) {
      S.bg = null; S.mask = null; S.mctx = null; S.tint = null; S.tctx = null; S.undo = [];
      requestRender();
      return;
    }
    const img = new Image();
    img.onload = () => {
      if (tok !== S.loadToken) return;
      const w = img.naturalWidth, h = img.naturalHeight;
      const bg = document.createElement("canvas"); bg.width = w; bg.height = h;
      bg.getContext("2d").drawImage(img, 0, 0);
      const mask = document.createElement("canvas"); mask.width = w; mask.height = h;
      const tint = document.createElement("canvas"); tint.width = w; tint.height = h;
      S.bg = bg; S.mask = mask; S.mctx = mask.getContext("2d", { willReadFrequently: true });
      S.tint = tint; S.tctx = tint.getContext("2d"); S.undo = [];
      if (maskDataUrl) {
        const mImg = new Image();
        mImg.onload = () => {
          if (tok !== S.loadToken || !S.mctx) return;
          const tmp = document.createElement("canvas"); tmp.width = w; tmp.height = h;
          const tctx = tmp.getContext("2d", { willReadFrequently: true });
          tctx.drawImage(mImg, 0, 0, w, h);
          const id = tctx.getImageData(0, 0, w, h);
          const d = id.data;
          for (let i = 0; i < d.length; i += 4) {
            const luma = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
            if (luma > 127) { d[i] = 255; d[i + 1] = 255; d[i + 2] = 255; d[i + 3] = 255; }
            else { d[i] = 0; d[i + 1] = 0; d[i + 2] = 0; d[i + 3] = 0; }
          }
          S.mctx.putImageData(id, 0, 0);
          attach(); requestRender();
        };
        mImg.src = maskDataUrl;
      }
      attach(); requestRender();
    };
    img.onerror = () => console.error("[qwen-mask-painter] Hintergrundbild konnte nicht geladen werden.");
    img.src = dataUrl;
  }
  function setBackground(dataUrl) {
    setBackgroundAndMask(dataUrl, "");
  }
  function exportMask() {
    if (!S.mask || !S.bg || !S.mctx) return "";
    const w = S.mask.width, h = S.mask.height;
    const d = S.mctx.getImageData(0, 0, w, h).data;
    let any = false;
    for (let i = 3; i < d.length; i += 4) { if (d[i] > 0) { any = true; break; } }
    if (!any) return "";
    const out = document.createElement("canvas"); out.width = w; out.height = h;
    const o = out.getContext("2d");
    o.fillStyle = "#000"; o.fillRect(0, 0, w, h); o.drawImage(S.mask, 0, 0);
    return out.toDataURL("image/png");
  }
  function isEditableTarget(el) {
    if (!el) return false;
    if (el.isContentEditable) return true;
    const tag = el.tagName;
    return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
  }
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && S.fullscreen) { ev.preventDefault(); ev.stopPropagation(); setFullscreen(false); return; }
    const tgt = (ev.composedPath && ev.composedPath()[0]) || ev.target;
    if (!(S.fullscreen || S.hovering) || isEditableTarget(tgt)) return;
    if (ev.code === "Space") {
      ev.preventDefault();
      if (!S.spaceDown) { S.spaceDown = true; syncCursor(); requestRender(); }
    } else if (ev.key === "+" || ev.key === "=") {
      ev.preventDefault();
      if (S.stage) zoomAt(1.35, S.stage.clientWidth / 2, S.stage.clientHeight / 2);
    } else if (ev.key === "-") {
      ev.preventDefault();
      if (S.stage) zoomAt(1 / 1.35, S.stage.clientWidth / 2, S.stage.clientHeight / 2);
    } else if (ev.key === "0") {
      ev.preventDefault();
      resetZoom();
    }
  }, true);
  document.addEventListener("keyup", (ev) => {
    if (ev.code === "Space" && S.spaceDown) { S.spaceDown = false; syncCursor(); requestRender(); }
  }, true);
  window.addEventListener("blur", () => {
    if (S.spaceDown) { S.spaceDown = false; syncCursor(); requestRender(); }
  });
  window.__qwenMaskPainter = {
    attach,
    setBackground,
    setBackgroundAndMask,
    exportMask,
    setFullscreen,
    zoomAt,
    resetZoom,
    getState: () => ({ zoom: S.zoom, panX: S.panX, panY: S.panY, fullscreen: S.fullscreen, tool: S.tool }),
  };
  attach();
  setInterval(attach, 1000);
})();
""".replace("__QMP_ENTER__", json.dumps(QWEN_EDITOR_FS_ENTER_LABEL)).replace(
    "__QMP_EXIT__", json.dumps(QWEN_EDITOR_FS_EXIT_LABEL)
).replace("__QMP_HOST_ID__", json.dumps(QWEN_MASK_PAINTER_HOST_ID)).replace(
    "__QMP_SYNC_BTN_ID__", json.dumps(QWEN_MASK_SYNC_BTN_ID)
).strip()

QWEN_MASK_PAINTER_INIT_JS = "() => {\n" + _QWEN_MASK_PAINTER_BOOTSTRAP + "\n}"
QWEN_MASK_SET_BG_JS = (
    "(bg, mode) => {\n" + _QWEN_MASK_PAINTER_BOOTSTRAP + "\n"
    "  if (mode !== " + json.dumps(QWEN_MODE_INPAINT_MANUAL) + ") { return; }\n"
    "  window.__qwenMaskPainter.setBackground(bg || \"\");\n}"
)
QWEN_MASK_RESTORE_JS = (
    "(bg, mask, mode) => {\n" + _QWEN_MASK_PAINTER_BOOTSTRAP + "\n"
    "  if (mode !== " + json.dumps(QWEN_MODE_INPAINT_MANUAL) + ") { return; }\n"
    "  window.__qwenMaskPainter.setBackgroundAndMask(bg || \"\", mask || \"\");\n}"
)
QWEN_MASK_EXPORT_JS = (
    "() => {\n" + _QWEN_MASK_PAINTER_BOOTSTRAP + "\n"
    "  return window.__qwenMaskPainter ? window.__qwenMaskPainter.exportMask() : \"\";\n}"
)
QWEN_MASK_PAINTER_HTML = '<div class="qmp-mount"></div>'

STUDIO_WAKELOCK_INIT_JS = """
() => {
  if (window.__studioWakeLockBound) return;
  window.__studioWakeLockBound = true;
  let sentinel = null;
  let desired = false;
  function findBtn() {
    let b = document.getElementById("studio-wakelock-btn");
    if (!b) { const ga = document.querySelector("gradio-app"); if (ga && ga.shadowRoot) b = ga.shadowRoot.getElementById("studio-wakelock-btn"); }
    return b;
  }
  function updateBtn() {
    const b = findBtn();
    if (!b) return;
    if (!("wakeLock" in navigator)) { b.style.display = "none"; return; }
    b.classList.toggle("wl-active", desired && !!sentinel);
    b.textContent = (desired && sentinel) ? "☀ Display aktiv" : "☾ Display wach halten";
  }
  async function acquire() {
    if (!("wakeLock" in navigator) || !desired) return;
    try {
      sentinel = await navigator.wakeLock.request("screen");
      sentinel.addEventListener("release", () => { sentinel = null; updateBtn(); });
    } catch (_) {
      sentinel = null;
    }
    updateBtn();
  }
  function release() {
    if (sentinel) { try { sentinel.release(); } catch (_) {} sentinel = null; }
    updateBtn();
  }
  function bind() {
    const b = findBtn();
    if (!b || b.dataset.wlBound) return;
    b.dataset.wlBound = "1";
    updateBtn();
    b.addEventListener("click", async () => {
      desired = !desired;
      if (desired) await acquire();
      else release();
    });
  }
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible" && desired && !sentinel) acquire();
  });
  bind();
  setInterval(bind, 1200);
}
""".strip()

_OUTPUT_VIEWER_BOOTSTRAP = """
(() => {
  if (window.__outputZoomViewer) { window.__outputZoomViewer.attach(); return; }
  const HOST_ID = __OZV_HOST_ID__;
  const SRC_IMG_ID = __OZV_SRC_IMG_ID__;
  const PREV_BTN_ID = __OZV_PREV_BTN_ID__;
  const NEXT_BTN_ID = __OZV_NEXT_BTN_ID__;
  const DEL_EXEC_BTN_ID = __OZV_DEL_EXEC_BTN_ID__;
  const ENTER = __OZV_ENTER__;
  const EXIT = __OZV_EXIT__;
  const MIN_ZOOM = 1;
  const BASE_MAX_ZOOM = 12;

  const S = {
    root: null, stage: null, img: null, empty: null, ro: null, mo: null, moTarget: null,
    scrollX: null, scrollXThumb: null, scrollY: null, scrollYThumb: null,
    prevBtn: null, nextBtn: null, edgePrevBtn: null, edgeNextBtn: null,
    counterEl: null, zoomOutBtn: null, zoomResetBtn: null, zoomInBtn: null,
    oneToOneBtn: null, fsBtn: null, dlLink: null, delBtn: null, captionEl: null,
    zoom: 1, panX: 0, panY: 0, natW: 0, natH: 0, baseS: 1,
    fullscreen: false, hovering: false, panning: false, panStart: null, pointerId: null,
    touches: new Map(), pinch: null, hadMultiTouch: false, swipeStart: null,
    lastTapTime: 0, lastTapX: 0, lastTapY: 0,
    currentPath: "", loadedUrl: "", lastPayload: null, directDelete: false,
    delArmed: false, delArmTimer: 0, raf: 0,
  };

  function findById(id) {
    let el = document.getElementById(id);
    if (!el) {
      const ga = document.querySelector("gradio-app");
      if (ga && ga.shadowRoot) el = ga.shadowRoot.getElementById(id);
    }
    return el;
  }
  function clickHiddenBtn(id) {
    const wrap = findById(id);
    const btn = wrap ? (wrap.tagName === "BUTTON" ? wrap : wrap.querySelector("button") || wrap) : null;
    if (btn && !btn.disabled) btn.click();
  }
  function makeEl(tag, cls, attrs) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (attrs) for (const k in attrs) e.setAttribute(k, attrs[k]);
    return e;
  }
  function isValidUrl(u) {
    if (!u || typeof u !== "string") return false;
    const s = u.trim();
    if (!s || s.startsWith("data:image/svg")) return false;
    return s.startsWith("http://") || s.startsWith("https://") || s.startsWith("/") || s.startsWith("data:") || s.startsWith("blob:");
  }
  function getGalleryThumbUrl(idx) {
    const gal = findById("viewer-gallery");
    if (!gal || typeof idx !== "number" || idx < 0) return "";
    const imgs = gal.querySelectorAll(".thumbnail-item img, .grid-container img");
    const im = imgs[idx];
    if (!im) return "";
    const u = im.currentSrc || im.getAttribute("src") || "";
    return isValidUrl(u) ? u : "";
  }
  function resolveUrl(imgData, payload) {
    if (imgData && typeof imgData === "object" && isValidUrl(imgData.url)) return imgData.url;
    if (typeof imgData === "string" && isValidUrl(imgData)) return imgData;
    const bridge = findById(SRC_IMG_ID);
    if (bridge) {
      const im = bridge.querySelector("img");
      if (im) {
        const u = im.currentSrc || im.getAttribute("src") || "";
        if (isValidUrl(u)) return u;
      }
    }
    if (payload && typeof payload.index === "number") {
      return getGalleryThumbUrl(payload.index);
    }
    return "";
  }
  function getMaxZoom() {
    if (!S.natW || !S.natH || !S.baseS) return BASE_MAX_ZOOM;
    return Math.max(BASE_MAX_ZOOM, Math.ceil(6 / Math.max(0.05, S.baseS)));
  }
  function computeFit() {
    if (!S.stage) return { w: 1, h: 1, baseS: 1, s: 1, dw: 0, dh: 0 };
    const w = Math.max(1, S.stage.clientWidth);
    const h = Math.max(1, S.stage.clientHeight);
    if (!S.natW || !S.natH) return { w, h, baseS: 1, s: 1, dw: 0, dh: 0 };
    const baseS = Math.min(w / S.natW, h / S.natH);
    const s = baseS * S.zoom;
    return { w, h, baseS, s, dw: S.natW * s, dh: S.natH * s };
  }
  function clampPan(f) {
    if (!S.natW || !S.natH) { S.panX = 0; S.panY = 0; return; }
    const maxPanX = Math.max(0, (f.dw - f.w) / (2 * f.s));
    const maxPanY = Math.max(0, (f.dh - f.h) / (2 * f.s));
    S.panX = Math.max(-maxPanX, Math.min(maxPanX, S.panX));
    S.panY = Math.max(-maxPanY, Math.min(maxPanY, S.panY));
  }
  function disarmDelete() {
    if (S.delArmTimer) { clearTimeout(S.delArmTimer); S.delArmTimer = 0; }
    S.delArmed = false;
    if (S.delBtn) {
      S.delBtn.classList.remove("ozv-armed");
      S.delBtn.textContent = "🗑";
      S.delBtn.title = S.directDelete
        ? "Bild sofort endgültig löschen"
        : "Löschen (2× klicken zum Bestätigen)";
    }
  }
  function armOrDelete() {
    if (!S.currentPath) return;
    if (S.directDelete || S.delArmed) {
      disarmDelete();
      clickHiddenBtn(DEL_EXEC_BTN_ID);
      return;
    }
    S.delArmed = true;
    if (S.delBtn) {
      S.delBtn.classList.add("ozv-armed");
      S.delBtn.textContent = "⚠️ Löschen?";
      S.delBtn.title = "Erneut klicken, um endgültig zu löschen";
    }
    S.delArmTimer = setTimeout(disarmDelete, 4000);
  }
  function requestRender() {
    if (S.raf) return;
    S.raf = requestAnimationFrame(render);
  }
  function render() {
    S.raf = 0;
    if (!S.root || !S.stage || !S.stage.isConnected) return;
    const hasImg = !!(S.loadedUrl && S.natW && S.natH);
    if (S.empty) S.empty.style.display = hasImg ? "none" : "flex";
    if (S.img) S.img.style.display = hasImg ? "block" : "none";
    const f = computeFit();
    S.baseS = f.baseS;
    if (hasImg) {
      clampPan(f);
      const x = f.w / 2 - (S.natW / 2 - S.panX) * f.s;
      const y = f.h / 2 - (S.natH / 2 - S.panY) * f.s;
      S.img.style.width = S.natW + "px";
      S.img.style.height = S.natH + "px";
      S.img.style.transform = "translate3d(" + x.toFixed(2) + "px," + y.toFixed(2) + "px,0) scale(" + f.s.toFixed(5) + ")";
      const showX = f.dw > f.w + 1;
      const showY = f.dh > f.h + 1;
      if (S.scrollX && S.scrollXThumb) {
        S.scrollX.style.display = showX ? "block" : "none";
        if (showX) {
          const frac = Math.min(1, f.w / f.dw);
          const pos = Math.max(0, Math.min(1, (-x) / Math.max(1, f.dw - f.w)));
          S.scrollXThumb.style.width = (frac * 100).toFixed(2) + "%";
          S.scrollXThumb.style.left = (pos * (1 - frac) * 100).toFixed(2) + "%";
        }
      }
      if (S.scrollY && S.scrollYThumb) {
        S.scrollY.style.display = showY ? "block" : "none";
        if (showY) {
          const frac = Math.min(1, f.h / f.dh);
          const pos = Math.max(0, Math.min(1, (-y) / Math.max(1, f.dh - f.h)));
          S.scrollYThumb.style.height = (frac * 100).toFixed(2) + "%";
          S.scrollYThumb.style.top = (pos * (1 - frac) * 100).toFixed(2) + "%";
        }
      }
    } else {
      if (S.scrollX) S.scrollX.style.display = "none";
      if (S.scrollY) S.scrollY.style.display = "none";
    }
    const zoomed = hasImg && S.zoom > 1.005;
    S.stage.classList.toggle("ozv-zoomed", zoomed);
    S.stage.classList.toggle("ozv-can-pan", zoomed && !S.panning);
    S.stage.classList.toggle("ozv-panning", S.panning);
    if (S.zoomResetBtn) S.zoomResetBtn.textContent = Math.round(S.zoom * 100) + "%";
    if (S.oneToOneBtn && hasImg) {
      const target1 = 1 / Math.max(0.01, S.baseS);
      S.oneToOneBtn.classList.toggle("ozv-primary", Math.abs(S.zoom - target1) < 0.08 && target1 > 1.05);
    }
  }
  function zoomTo(nextZoom, cxCss, cyCss) {
    if (!S.natW || !S.natH || !S.stage) return;
    const f = computeFit();
    const maxZ = getMaxZoom();
    const clamped = Math.max(MIN_ZOOM, Math.min(maxZ, nextZoom));
    if (clamped <= 1.004) {
      S.zoom = 1; S.panX = 0; S.panY = 0;
    } else {
      const imgX = (cxCss - (f.w / 2 - (S.natW / 2 - S.panX) * f.s)) / f.s;
      const imgY = (cyCss - (f.h / 2 - (S.natH / 2 - S.panY) * f.s)) / f.s;
      const newS = f.baseS * clamped;
      S.zoom = clamped;
      S.panX = (cxCss - f.w / 2) / newS - (imgX - S.natW / 2);
      S.panY = (cyCss - f.h / 2) / newS - (imgY - S.natH / 2);
      clampPan({ w: f.w, h: f.h, baseS: f.baseS, s: newS, dw: S.natW * newS, dh: S.natH * newS });
    }
    requestRender();
  }
  function zoomAt(factor, cxCss, cyCss) {
    zoomTo(S.zoom * factor, cxCss, cyCss);
  }
  function resetZoom() {
    S.zoom = 1; S.panX = 0; S.panY = 0;
    requestRender();
  }
  function toggleOneToOne(cxCss, cyCss) {
    if (!S.natW || !S.natH || !S.stage) return;
    const f = computeFit();
    const cx = typeof cxCss === "number" ? cxCss : f.w / 2;
    const cy = typeof cyCss === "number" ? cyCss : f.h / 2;
    const oneToOne = 1 / Math.max(0.01, f.baseS);
    if (S.zoom > 1.05 && Math.abs(S.zoom - oneToOne) < 0.12) {
      resetZoom();
    } else {
      const target = oneToOne > 1.05 ? oneToOne : 2.5;
      zoomTo(Math.min(getMaxZoom(), target), cx, cy);
    }
  }
  function toggleDoubleTapZoom(cxCss, cyCss) {
    if (!S.natW || !S.natH) return;
    if (S.zoom > 1.08) {
      resetZoom();
      return;
    }
    const f = computeFit();
    const target = Math.max(2.5, Math.min(getMaxZoom(), 1 / Math.max(0.01, f.baseS)));
    zoomTo(target, cxCss, cyCss);
  }
  function getPinch() {
    const pts = Array.from(S.touches.values());
    if (pts.length < 2) return null;
    const a = pts[0], b = pts[1];
    return {
      dist: Math.max(1, Math.hypot(b.x - a.x, b.y - a.y)),
      midX: (a.x + b.x) / 2,
      midY: (a.y + b.y) / 2,
    };
  }
  function onWheel(e) {
    if (!S.natW || !S.natH) return;
    e.preventDefault();
    const r = S.stage.getBoundingClientRect();
    const cx = e.clientX - r.left;
    const cy = e.clientY - r.top;
    const step = e.ctrlKey
      ? (-e.deltaY * 0.012)
      : (-Math.sign(e.deltaY) * Math.min(0.28, Math.max(0.12, Math.abs(e.deltaY) / 380)));
    zoomAt(Math.exp(step), cx, cy);
  }
  function onDoubleClick(e) {
    if (!S.natW || !S.natH || e.target.closest(".ozv-nav-edge")) return;
    const r = S.stage.getBoundingClientRect();
    toggleDoubleTapZoom(e.clientX - r.left, e.clientY - r.top);
  }
  function onPointerDown(e) {
    if (e.target.closest(".ozv-nav-edge")) return;
    const r = S.stage.getBoundingClientRect();
    const lx = e.clientX - r.left;
    const ly = e.clientY - r.top;
    if (e.pointerType === "touch") {
      S.touches.set(e.pointerId, { x: lx, y: ly });
      if (S.touches.size === 2) {
        e.preventDefault();
        S.hadMultiTouch = true;
        S.panning = false; S.panStart = null; S.swipeStart = null;
        try { S.stage.setPointerCapture(e.pointerId); } catch (_) {}
        const g = getPinch();
        if (g && S.natW && S.natH) {
          const f = computeFit();
          const imgX = (g.midX - (f.w / 2 - (S.natW / 2 - S.panX) * f.s)) / f.s;
          const imgY = (g.midY - (f.h / 2 - (S.natH / 2 - S.panY) * f.s)) / f.s;
          S.pinch = { dist: g.dist, zoom: S.zoom, imgX, imgY };
        }
        return;
      }
      if (S.touches.size > 2) { e.preventDefault(); return; }
      if (S.zoom > 1.005 && S.natW && S.natH) {
        e.preventDefault();
        try { S.stage.setPointerCapture(e.pointerId); } catch (_) {}
        S.panning = true; S.pointerId = e.pointerId;
        S.panStart = { clientX: e.clientX, clientY: e.clientY, panX: S.panX, panY: S.panY };
        S.swipeStart = null;
        requestRender();
      } else {
        S.swipeStart = { x: e.clientX, y: e.clientY, lx, ly, t: Date.now() };
      }
      return;
    }
    if (e.button !== 0 || S.zoom <= 1.005 || !S.natW || !S.natH) return;
    e.preventDefault();
    try { S.stage.setPointerCapture(e.pointerId); } catch (_) {}
    S.panning = true; S.pointerId = e.pointerId;
    S.panStart = { clientX: e.clientX, clientY: e.clientY, panX: S.panX, panY: S.panY };
    requestRender();
  }
  function onPointerMove(e) {
    if (e.pointerType === "touch" && S.touches.has(e.pointerId)) {
      const r = S.stage.getBoundingClientRect();
      S.touches.set(e.pointerId, { x: e.clientX - r.left, y: e.clientY - r.top });
      if (S.touches.size >= 2 && S.pinch && S.natW && S.natH) {
        e.preventDefault();
        const g = getPinch();
        if (g) {
          const f = computeFit();
          const nextZ = Math.max(MIN_ZOOM, Math.min(getMaxZoom(), S.pinch.zoom * (g.dist / S.pinch.dist)));
          if (nextZ <= 1.004) {
            S.zoom = 1; S.panX = 0; S.panY = 0;
          } else {
            const newS = f.baseS * nextZ;
            S.zoom = nextZ;
            S.panX = (g.midX - f.w / 2) / newS - (S.pinch.imgX - S.natW / 2);
            S.panY = (g.midY - f.h / 2) / newS - (S.pinch.imgY - S.natH / 2);
            clampPan({ w: f.w, h: f.h, baseS: f.baseS, s: newS, dw: S.natW * newS, dh: S.natH * newS });
          }
          requestRender();
        }
        return;
      }
      if (S.hadMultiTouch) return;
    }
    if (S.panning && e.pointerId === S.pointerId && S.panStart) {
      e.preventDefault();
      const f = computeFit();
      const dx = e.clientX - S.panStart.clientX;
      const dy = e.clientY - S.panStart.clientY;
      S.panX = S.panStart.panX + dx / Math.max(0.001, f.s);
      S.panY = S.panStart.panY + dy / Math.max(0.001, f.s);
      clampPan(f);
      requestRender();
    }
  }
  function onPointerUp(e) {
    if (e.pointerType === "touch") {
      S.touches.delete(e.pointerId);
      if (S.touches.size < 2) S.pinch = null;
      if (S.touches.size === 0 && S.hadMultiTouch) {
        S.hadMultiTouch = false;
        S.swipeStart = null;
      } else if (S.swipeStart && !S.panning && !S.hadMultiTouch && S.zoom <= 1.01) {
        const dt = Date.now() - S.swipeStart.t;
        const dx = e.clientX - S.swipeStart.x;
        const dy = e.clientY - S.swipeStart.y;
        const sw = S.swipeStart;
        S.swipeStart = null;
        if (dt < 600 && Math.abs(dx) > 55 && Math.abs(dx) > 1.4 * Math.abs(dy)) {
          clickHiddenBtn(dx < 0 ? NEXT_BTN_ID : PREV_BTN_ID);
        } else if (dt < 280 && Math.hypot(dx, dy) < 14) {
          const now = Date.now();
          if (now - S.lastTapTime < 320 && Math.hypot(sw.lx - S.lastTapX, sw.ly - S.lastTapY) < 40) {
            S.lastTapTime = 0;
            toggleDoubleTapZoom(sw.lx, sw.ly);
          } else {
            S.lastTapTime = now; S.lastTapX = sw.lx; S.lastTapY = sw.ly;
          }
        }
      }
    }
    if (S.panning && e.pointerId === S.pointerId) {
      S.panning = false; S.panStart = null;
      try { S.stage.releasePointerCapture(e.pointerId); } catch (_) {}
      requestRender();
    }
  }
  function highlightThumbnail(idx, scrollIntoView) {
    const gal = findById("viewer-gallery");
    if (!gal) return;
    const btns = gal.querySelectorAll("button.thumbnail-item, .grid-container > button");
    btns.forEach((b, i) => {
      const active = i === idx;
      b.classList.toggle("ozv-thumb-active", active);
      if (active && scrollIntoView) {
        try { b.scrollIntoView({ block: "nearest", inline: "nearest" }); } catch (_) {}
      }
    });
  }
  function updateControls() {
    const p = S.lastPayload;
    const total = (p && typeof p.total === "number") ? p.total : 0;
    const idx = (p && typeof p.index === "number") ? p.index : -1;
    const hasImg = !!(p && p.hasImage && S.currentPath);
    const canStep = hasImg && total > 1;
    if (S.prevBtn) S.prevBtn.disabled = !canStep;
    if (S.nextBtn) S.nextBtn.disabled = !canStep;
    if (S.edgePrevBtn) S.edgePrevBtn.disabled = !canStep;
    if (S.edgeNextBtn) S.edgeNextBtn.disabled = !canStep;
    if (S.counterEl) S.counterEl.textContent = hasImg ? ((idx + 1) + " / " + total) : "0 / 0";
    if (S.zoomOutBtn) S.zoomOutBtn.disabled = !hasImg;
    if (S.zoomResetBtn) S.zoomResetBtn.disabled = !hasImg;
    if (S.zoomInBtn) S.zoomInBtn.disabled = !hasImg;
    if (S.oneToOneBtn) S.oneToOneBtn.disabled = !hasImg;
    if (S.delBtn) S.delBtn.disabled = !hasImg;
    if (S.dlLink) {
      if (hasImg && S.loadedUrl) {
        S.dlLink.href = S.loadedUrl;
        S.dlLink.setAttribute("download", (p && p.name) || "output.png");
        S.dlLink.removeAttribute("aria-disabled");
      } else {
        S.dlLink.removeAttribute("href");
        S.dlLink.setAttribute("aria-disabled", "true");
      }
    }
    if (S.captionEl) {
      if (hasImg && p) {
        const parts = [p.rel || p.name || ""];
        if (p.dims) parts.push(p.dims);
        if (p.size) parts.push(p.size);
        if (p.mtime) parts.push(p.mtime);
        S.captionEl.textContent = parts.filter(Boolean).join(" · ");
      } else {
        S.captionEl.textContent = "";
      }
    }
  }
  function loadImageUrl(url) {
    if (!S.img || !url) return;
    S.loadedUrl = url;
    S.img.onload = () => {
      S.natW = S.img.naturalWidth || 0;
      S.natH = S.img.naturalHeight || 0;
      updateControls();
      requestRender();
    };
    S.img.onerror = () => {
      S.natW = 0; S.natH = 0;
      requestRender();
    };
    S.img.src = url;
    if (S.img.complete && S.img.naturalWidth) {
      S.natW = S.img.naturalWidth;
      S.natH = S.img.naturalHeight;
    }
    updateControls();
    requestRender();
  }
  function buildRoot() {
    const root = makeEl("div", "ozv-root");
    const bar = makeEl("div", "ozv-toolbar");

    const navGrp = makeEl("div", "ozv-group");
    const prevBtn = makeEl("button", "ozv-btn", { type: "button", title: "Vorheriges Bild (←)" });
    prevBtn.textContent = "◀";
    const counterEl = makeEl("span", "ozv-counter");
    counterEl.textContent = "0 / 0";
    const nextBtn = makeEl("button", "ozv-btn", { type: "button", title: "Nächstes Bild (→)" });
    nextBtn.textContent = "▶";
    navGrp.append(prevBtn, counterEl, nextBtn);

    const zoomGrp = makeEl("div", "ozv-group");
    const zoomOutBtn = makeEl("button", "ozv-btn", { type: "button", title: "Herauszoomen (−)" });
    zoomOutBtn.textContent = "−";
    const zoomResetBtn = makeEl("button", "ozv-btn ozv-zoom-val", { type: "button", title: "Einpassen / 100% (0)" });
    zoomResetBtn.textContent = "100%";
    const zoomInBtn = makeEl("button", "ozv-btn", { type: "button", title: "Hineinzoomen (+)" });
    zoomInBtn.textContent = "+";
    const oneToOneBtn = makeEl("button", "ozv-btn", { type: "button", title: "Originalpixel 1:1 / Einpassen (1)" });
    oneToOneBtn.textContent = "1:1";
    zoomGrp.append(zoomOutBtn, zoomResetBtn, zoomInBtn, oneToOneBtn);

    const actGrp = makeEl("div", "ozv-group");
    const fsBtn = makeEl("button", "ozv-btn ozv-primary", { type: "button", title: "Vollbild-Lightbox (F / Esc)" });
    fsBtn.textContent = ENTER;
    const dlLink = makeEl("a", "ozv-btn ozv-download", { title: "Originalbild herunterladen", "aria-disabled": "true" });
    dlLink.textContent = "⬇";
    const delBtn = makeEl("button", "ozv-btn ozv-danger", { type: "button", title: "Bild löschen (2× klicken)" });
    delBtn.textContent = "🗑";
    actGrp.append(fsBtn, dlLink, delBtn);

    bar.append(navGrp, zoomGrp, actGrp);

    const stage = makeEl("div", "ozv-stage");
    const img = makeEl("img", "ozv-img", { alt: "Output-Vorschau", draggable: "false" });
    const empty = makeEl("div", "ozv-empty");
    empty.textContent = "Noch kein Bild ausgewählt – links in der Galerie anklicken.";
    const edgePrevBtn = makeEl("button", "ozv-btn ozv-nav-edge ozv-nav-prev", { type: "button", title: "Vorheriges Bild (←)" });
    edgePrevBtn.textContent = "‹";
    const edgeNextBtn = makeEl("button", "ozv-btn ozv-nav-edge ozv-nav-next", { type: "button", title: "Nächstes Bild (→)" });
    edgeNextBtn.textContent = "›";
    const scrollX = makeEl("div", "ozv-scroll-x");
    const scrollXThumb = makeEl("div", "ozv-scroll-thumb");
    scrollX.append(scrollXThumb);
    const scrollY = makeEl("div", "ozv-scroll-y");
    const scrollYThumb = makeEl("div", "ozv-scroll-thumb");
    scrollY.append(scrollYThumb);
    stage.append(img, empty, edgePrevBtn, edgeNextBtn, scrollX, scrollY);

    const captionEl = makeEl("div", "ozv-caption");
    root.append(bar, stage, captionEl);

    S.prevBtn = prevBtn; S.nextBtn = nextBtn; S.counterEl = counterEl;
    S.zoomOutBtn = zoomOutBtn; S.zoomResetBtn = zoomResetBtn; S.zoomInBtn = zoomInBtn;
    S.oneToOneBtn = oneToOneBtn; S.fsBtn = fsBtn; S.dlLink = dlLink; S.delBtn = delBtn;
    S.stage = stage; S.img = img; S.empty = empty;
    S.edgePrevBtn = edgePrevBtn; S.edgeNextBtn = edgeNextBtn;
    S.scrollX = scrollX; S.scrollXThumb = scrollXThumb;
    S.scrollY = scrollY; S.scrollYThumb = scrollYThumb;
    S.captionEl = captionEl;

    prevBtn.addEventListener("click", () => clickHiddenBtn(PREV_BTN_ID));
    nextBtn.addEventListener("click", () => clickHiddenBtn(NEXT_BTN_ID));
    edgePrevBtn.addEventListener("click", () => clickHiddenBtn(PREV_BTN_ID));
    edgeNextBtn.addEventListener("click", () => clickHiddenBtn(NEXT_BTN_ID));
    zoomInBtn.addEventListener("click", () => zoomAt(1.35, stage.clientWidth / 2, stage.clientHeight / 2));
    zoomOutBtn.addEventListener("click", () => zoomAt(1 / 1.35, stage.clientWidth / 2, stage.clientHeight / 2));
    zoomResetBtn.addEventListener("click", () => resetZoom());
    oneToOneBtn.addEventListener("click", () => toggleOneToOne());
    fsBtn.addEventListener("click", () => setFullscreen(!S.fullscreen));
    delBtn.addEventListener("click", () => armOrDelete());

    stage.addEventListener("wheel", onWheel, { passive: false });
    stage.addEventListener("dblclick", onDoubleClick);
    stage.addEventListener("pointerenter", () => { S.hovering = true; });
    stage.addEventListener("pointerleave", () => { S.hovering = false; });
    stage.addEventListener("pointerdown", onPointerDown);
    stage.addEventListener("pointermove", onPointerMove);
    stage.addEventListener("pointerup", onPointerUp);
    stage.addEventListener("pointercancel", onPointerUp);

    return root;
  }
  function observeSrcBridge() {
    const bridge = findById(SRC_IMG_ID);
    if (!bridge || S.moTarget === bridge) return;
    if (S.mo) S.mo.disconnect();
    S.moTarget = bridge;
    S.mo = new MutationObserver(() => {
      if (!S.currentPath || !S.lastPayload) return;
      const im = bridge.querySelector("img");
      if (!im) return;
      const u = im.currentSrc || im.getAttribute("src") || "";
      if (isValidUrl(u) && u !== S.loadedUrl) {
        loadImageUrl(u);
      }
    });
    S.mo.observe(bridge, { childList: true, subtree: true, attributes: true, attributeFilter: ["src"] });
  }
  function bindStage() {
    if (!S.root || !S.stage) return;
    if (S.ro) S.ro.disconnect();
    S.ro = new ResizeObserver(() => requestRender());
    S.ro.observe(S.stage);
    requestRender();
  }
  function attach() {
    if (!S.root) S.root = buildRoot();
    observeSrcBridge();
    if (S.fullscreen) {
      if (!S.root.isConnected) document.body.appendChild(S.root);
      bindStage();
      return;
    }
    const host = findById(HOST_ID);
    if (!host) return;
    if (S.root.parentNode !== host) {
      host.appendChild(S.root);
      bindStage();
      updateControls();
    }
  }
  function setFullscreen(on) {
    attach();
    if (!S.root) return;
    S.fullscreen = !!on;
    if (S.fullscreen) document.body.appendChild(S.root);
    else {
      const host = findById(HOST_ID);
      if (host) host.appendChild(S.root);
    }
    S.root.classList.toggle("ozv-fullscreen", S.fullscreen);
    document.documentElement.classList.toggle("ozv-fs-open", S.fullscreen);
    document.body.classList.toggle("ozv-fs-open", S.fullscreen);
    if (S.fsBtn) S.fsBtn.textContent = S.fullscreen ? EXIT : ENTER;
    bindStage();
  }
  function setDirectDelete(on) {
    S.directDelete = !!on;
    disarmDelete();
  }
  function sync(imgData, payloadJson) {
    attach();
    let payload = null;
    if (typeof payloadJson === "string" && payloadJson.trim()) {
      try { payload = JSON.parse(payloadJson); } catch (_) { payload = null; }
    } else if (payloadJson && typeof payloadJson === "object") {
      payload = payloadJson;
    }
    if (!payload) return;
    const prevPath = S.currentPath;
    const nextPath = (payload.hasImage && payload.path) ? String(payload.path) : "";
    const pathChanged = nextPath !== prevPath;
    S.lastPayload = payload;
    S.currentPath = nextPath;
    if (typeof payload.directDelete === "boolean") {
      S.directDelete = payload.directDelete;
    }
    if (pathChanged) {
      disarmDelete();
      S.zoom = 1; S.panX = 0; S.panY = 0;
      S.touches.clear(); S.pinch = null; S.hadMultiTouch = false; S.swipeStart = null;
      if (!nextPath) {
        S.loadedUrl = "";
        S.natW = 0; S.natH = 0;
        if (S.img) S.img.removeAttribute("src");
        updateControls();
        highlightThumbnail(-1, false);
        requestRender();
        return;
      }
      const nextUrl = resolveUrl(imgData, payload);
      if (nextUrl) {
        loadImageUrl(nextUrl);
      } else {
        S.loadedUrl = "";
        S.natW = 0; S.natH = 0;
        updateControls();
        requestRender();
      }
      highlightThumbnail(payload.index, true);
      return;
    }
    // Same image path: preserve zoom & pan across 5s live auto-refreshes
    if (nextPath && !S.loadedUrl) {
      const nextUrl = resolveUrl(imgData, payload);
      if (nextUrl) loadImageUrl(nextUrl);
    }
    disarmDelete();
    updateControls();
    highlightThumbnail(payload.index, false);
    requestRender();
  }
  function isEditableTarget(el) {
    if (!el) return false;
    if (el.isContentEditable) return true;
    const tag = el.tagName;
    return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
  }
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && S.fullscreen) {
      ev.preventDefault(); ev.stopPropagation(); setFullscreen(false); return;
    }
    const tgt = (ev.composedPath && ev.composedPath()[0]) || ev.target;
    if (!(S.fullscreen || S.hovering) || isEditableTarget(tgt)) return;
    if (ev.key === "ArrowLeft") {
      ev.preventDefault(); clickHiddenBtn(PREV_BTN_ID);
    } else if (ev.key === "ArrowRight") {
      ev.preventDefault(); clickHiddenBtn(NEXT_BTN_ID);
    } else if (ev.key === "+" || ev.key === "=") {
      ev.preventDefault(); if (S.stage) zoomAt(1.35, S.stage.clientWidth / 2, S.stage.clientHeight / 2);
    } else if (ev.key === "-") {
      ev.preventDefault(); if (S.stage) zoomAt(1 / 1.35, S.stage.clientWidth / 2, S.stage.clientHeight / 2);
    } else if (ev.key === "0") {
      ev.preventDefault(); resetZoom();
    } else if (ev.key === "1") {
      ev.preventDefault(); toggleOneToOne();
    } else if (ev.key === "f" || ev.key === "F") {
      ev.preventDefault(); setFullscreen(!S.fullscreen);
    }
  }, true);

  window.__outputZoomViewer = {
    attach,
    sync,
    setDirectDelete,
    setFullscreen,
    zoomAt,
    resetZoom,
    getState: () => ({ zoom: S.zoom, panX: S.panX, panY: S.panY, fullscreen: S.fullscreen, path: S.currentPath }),
  };
  attach();
  setInterval(attach, 1000);
})();
""".replace("__OZV_HOST_ID__", json.dumps(OUTPUT_VIEWER_HOST_ID)).replace(
    "__OZV_SRC_IMG_ID__", json.dumps(OUTPUT_VIEWER_SRC_IMG_ID)
).replace("__OZV_PREV_BTN_ID__", json.dumps(OUTPUT_VIEWER_PREV_BTN_ID)).replace(
    "__OZV_NEXT_BTN_ID__", json.dumps(OUTPUT_VIEWER_NEXT_BTN_ID)
).replace("__OZV_DEL_EXEC_BTN_ID__", json.dumps(OUTPUT_VIEWER_DELETE_EXEC_BTN_ID)).replace(
    "__OZV_ENTER__", json.dumps(OUTPUT_VIEWER_FS_ENTER_LABEL)
).replace("__OZV_EXIT__", json.dumps(OUTPUT_VIEWER_FS_EXIT_LABEL)).strip()

OUTPUT_VIEWER_INIT_JS = "() => {\n" + _OUTPUT_VIEWER_BOOTSTRAP + "\n}"
OUTPUT_VIEWER_SYNC_JS = (
    "(imgData, payloadJson) => {\n" + _OUTPUT_VIEWER_BOOTSTRAP + "\n"
    "  if (window.__outputZoomViewer) window.__outputZoomViewer.sync(imgData, payloadJson);\n}"
)
OUTPUT_VIEWER_SET_DIRECT_DELETE_JS = (
    "(enabled) => {\n" + _OUTPUT_VIEWER_BOOTSTRAP + "\n"
    "  if (window.__outputZoomViewer) window.__outputZoomViewer.setDirectDelete(!!enabled);\n}"
)
OUTPUT_VIEWER_HTML = '<div class="ozv-mount"></div>'

STUDIO_HEADER_HTML = """
<div class="studio-header">
  <div class="studio-header-main">
    <div class="studio-header-title">Qwen-Image-2.1 &amp; MiniMax H3 Studio</div>
  </div>
  <div class="studio-header-meta">
    <span class="studio-header-badge">● Single-Session · Geräte-Sync</span>
    <button type="button" id="studio-wakelock-btn" class="studio-wakelock-btn" title="Hält den Smartphone-Bildschirm bei Bedarf wach">☾ Display wach halten</button>
  </div>
</div>
""".strip()

HELP_GUIDE_MD = """## Hilfe & Anleitung

### Schnellstart (6 Schritte)
1. **Modell & Modus wählen:** Oben zwischen **Qwen-Image-2.1** (Bilder bearbeiten/erzeugen) und **MiniMax H3 · 10Eros-Max** (Bild → Video + nativer Ton) wählen. Bei Qwen darunter den Modus festlegen.
2. **Bild(er) hochladen:** Eingabebild (`<image1>`) hochladen. Im **Standard**-Modus kann das Feld für reines Text-zu-Bild auch leer bleiben.
3. **Maske festlegen (nur bei Inpainting):** Entweder per Text-Begriff (**Inpainting per Prompt**) oder per rotem Pinsel (**Manuelles Inpainting**).
4. **Prompt schreiben:** Beschreibe genau, was geändert werden und was unverändert bleiben soll.
5. **Preset / Modus wählen (optional):** Bei Qwen eines der 7 Schnell-Presets wählen; bei MiniMax H3 zwischen **⚡ Turbo** (8 Steps, schnell) und **🎬 Qualität** (20 Steps ohne Turbo, langsamer, besserer Ton) umschalten.
6. **Generieren:** Auf **▶ Generieren** klicken – rechts erscheinen Ergebnis, Galerie bzw. Video mit Ton und Fortschritt.

---

### Die drei Qwen-Modi
- **Standard (Vollbild-Edit / T2I):** Bearbeitet das gesamte Bild gemäß Prompt (oder erzeugt ohne Eingabebild ein neues Bild per Text-to-Image). Unterstützt Bulk-Stapelverarbeitung und `<image2>`-Referenzbild.
- **Inpainting per Prompt (Auto-Maske: Florence-2 + SAM2):** Erkennt das gewünschte Objekt automatisch über einen englischen Begriff (z. B. `clothing`, `shirt`, `dress`) und ändert **nur** diesen Bereich; alles außerhalb der Maske bleibt 100 % vom Original erhalten. Unterstützt ebenfalls den Bulk-Modus.
- **Manuelles Inpainting (Pinsel / Masken-Upload):** Das oben hochgeladene Bild wird automatisch verkleinert (max. 1024 px) in den leichten Canvas-Masken-Editor geladen. Übermale dort mit **🖌 Pinsel** (Anzeigefarbe Rot, Grün oder Weiß; Größe anpassbar) den gewünschten Bereich oder korrigiere mit **⌫ Radierer**, **↶ Rückgängig** und **✕ Maske leeren**. Zum genauen Arbeiten zoomst du per Mausrad oder **+ / −** (`100%` setzt zurück) bis `1200 %` ins Bild hinein und verschiebst den Ausschnitt per **✋ Verschieben**, Rechts-/Mittelklick-Ziehen oder `Leertaste`+Ziehen. Per **⛶ Vollbildmodus** lässt sich der Editor auf den gesamten Bildschirm vergrößern (`Esc` zum Beenden), wobei Pinselstriche erhalten bleiben. Während des Malens findet kein Upload statt – die Maske wird erst bei **▶ Generieren** einmalig übertragen und automatisch auf das Original in **voller Auflösung** skaliert (oder lade im Accordion eine fertige Schwarz/Weiß-Maske hoch).

---

### MiniMax H3 · 10Eros-Max v1.0 (Video + Stereo-Ton)
- **⚡ Turbo (Standard):** Nutzt `10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ` (Hybrid/FL2VA, pixelgenaues Startbild, optional auch Endbild). Standard: `8 Steps`, `euler / simple`, `CFG 1.0`.
- **🎬 Qualität (ohne Turbo):** Nutzt `10Eros_Max_raw_v1.0_ref2va_int8` ohne Turbo-Verschmelzung. Standard: `20 Steps`, `res_multistep / simple`, `CFG 1.0`. Im `Auto`-Conditioning-Modus läuft `raw_v1.0_ref2va` nativ über `MiniMaxH3ReferenceToVideo` (`<Picture 1>`, optional `<Picture 2>` Gesichts-Close-up) + `MiniMaxH3AddGuide`-Startbild-Anker.
- **✨ 2-Pass 3D-Latent-Upscaler (Standard an):** Erzeugt in Pass 1 das Video bei `480p`/`640p` (~0.4–0.7 MP), skaliert den 24-Kanal-Video-Latent per `MiniMaxH3LatentUpscaleWithModel` (`minimax_h3_latent_upscaler_3d_v1_bf16.safetensors`) direkt im Latent-Raum auf Zielauflösung (`720p` oder `1080p`) hoch und verfeinert in Pass 2 mit invertiertem `shift_video=12.0`-Sigma (`denoise` ~`0.30`) & High-Res-Startbild-Anker für deutlich stabilere, schärfere Gesichter. Die Tonspur bleibt verlustfrei aus Pass 1 erhalten.
- **👤 Startbild-Face-Fix (Standard an, zensurfrei):** Nach der Videogenerierung (oder einzeln über **„👤 Face-Fix jetzt auf aktuelles Video anwenden“**) verankert eine reine ONNX-Pipeline (`SCRFD` + `ArcFace` + `inswapper_128` + `GFPGANv1.4`) alle Startbild-Gesichter per 1-zu-1-Tracking im gesamten Video zurück auf das Original (optional geschärft über `<Picture 2>` Gesichts-Close-up). Neu ins Bild tretende fremde Personen bleiben unberührt; die Tonspur bleibt verlustfrei erhalten.
- **Gesichts-Referenz & Conditioning-Modus:** Über `Conditioning / Identitäts-Anker` lässt sich zwischen `Auto`, `I2V`, `Ref2VA + Start-Anker` und `Ref2VA pur` wählen. Optional kannst du unter **Endbild & Gesichts-Referenz** ein scharfes Gesichts-Close-up (`<Picture 2>`) hinterlegen (`ref_image_size = max` für beste Identitätstreue).
- **🔊 Tonspur umschaltbar:** Über die Checkbox `🔊 Nativen H3-Ton (Audio) generieren` lässt sich die Tonspur komplett ausschalten (stummes MP4, überspringt Audio-VAE).
- **✨ Prompt verbessern (KI):** Analysiert auf Wunsch das Startbild (und optional Endbild) lokal mit `Huihui-Qwen3-VL-4B-abliterated` und formuliert aus kurzen Stichworten einen detaillierten englischen MiniMax-H3-Video- und Audio-Prompt.
- **Dauer & Auflösung:** `24 FPS` auf dem H3-Blockraster (`17k + 5` Frames, z. B. `5 s → 124 Frames`, bis `15 s`), `480p`, `720p` *(Standard)* oder `1080p (2-Pass HD)` (Seitenverhältnis wählbar, Vielfache von `32`).

---

### Jeder Knopf erklärt

| Knopf | Wo | Was er macht |
| --- | --- | --- |
| **Sofort stoppen (ComfyUI)** | Kopfleiste (oben rechts) | Bricht jede laufende Generierung sofort im aktuellen Step ab (`/interrupt`) und leert die ComfyUI-Warteschlange. Bereits fertige Bilder einer Serie bleiben erhalten. |
| **VRAM / RAM jetzt leeren (/free)** | Kopfleiste (oben rechts) | Entlädt alle geladenen Modelle aus dem GPU-VRAM und System-RAM. Hilfreich bei Speicherproblemen; beim nächsten Lauf werden die Modelle frisch geladen (dauert etwas länger). |
| **Turbo** | Qwen → ⑤ Preset | Stellt 8 Steps, CFG 1.0, Omni-LoRA 1.0 + 8-Step-Turbo-LoRA 1.0, `euler`/`simple`, Fotorealismus-Boost an und Originalauflösung ein. **Behält deinen Prompt bei.** |
| **turbonu** | Qwen → ⑤ Preset | Wie Turbo auf BF16 in Originalauflösung mit 5 Varianten pro Bild und vorbelegtem `<image1>`-Prompt. |
| **Max-Qualität** | Qwen → ⑤ Preset | BF16, 26 Steps, CFG 3.5, CFGNorm 1.0, Omni-LoRA 0.80, `res_multistep`/`simple`, 1280 px, Fotorealismus-Boost aus, 2 Varianten + vorbelegter Prompt. |
| **nacktscanner** | Qwen → ⑤ Preset | BF16, 8 Steps, CFG 1.0, Omni + Turbo-LoRA 1.0, `euler`/`simple`, 1280 px, Fotorealismus-Boost an, 2 Varianten + Semi-Sheer-Prompt. |
| **nacktscanner quality** | Qwen → ⑤ Preset | BF16, 26 Steps, CFG 5.0, CFGNorm 1.0, Omni-LoRA 1.0 (ohne Turbo-LoRA), `res_multistep`/`simple`, 1280 px, Fotorealismus-Boost aus, 2 Varianten + Semi-Sheer-Prompt. |
| **Quality Breast more real sag** | Qwen → ⑤ Preset | BF16, 26 Steps, CFG 3.5, CFGNorm 1.0, Omni-LoRA 1.0 (ohne Turbo-LoRA), `res_multistep`/`simple`, 1280 px, Fotorealismus-Boost aus, 2 Varianten + Breast-Reshape-Prompt. |
| **transbikini** | Qwen → ⑤ Preset | BF16, 8 Steps, CFG 1.0, Omni + Turbo-LoRA 1.0, `euler`/`simple`, 1280 px, Fotorealismus-Boost an, 2 Varianten + Translucent-Bikini-Prompt. |
| **Nur Maske testen (Vorschau)** | Qwen → ③ Maske (Prompt) | Führt nur Florence-2 + SAM2 + Grow/Blur aus und zeigt die erzeugte Maske rechts als Vorschau, ohne ein Bild zu generieren – ideal zum schnellen Testen des Masken-Prompts. |
| **Bild in Masken-Editor laden / Maske zurücksetzen** | Qwen → ③ Maske (Manuell) | Lädt das oben hochgeladene Eingabebild verkleinert (max. 1024 px) neu in den Masken-Editor und löscht alle bisherigen Pinselstriche. |
| **⛶ Vollbildmodus** | Qwen → ③ Maske (Manuell) | Öffnet bzw. schließt den Canvas-Masken-Editor im Vollbildmodus über das gesamte Browserfenster (auch per `Esc` beendbar); Pinsel, Radierer, Zoom (`+`/`−`/Mausrad), Verschieben (`✋`/Rechtsklick/`Leertaste`), Größe, Rückgängig, Maske leeren und gezeichnete Striche bleiben ohne Server-Upload erhalten. |
| **LoRAs aktualisieren** | Qwen → Feineinstellungen | Scannt `/workspace/ComfyUI/models/loras` neu (z. B. nach Upload eigener LoRAs per JupyterLab) ohne Neustart. |
| **▶ Generieren** | Qwen → ⑥ Generieren | Startet die Qwen-Generierung mit den aktuellen Einstellungen und streamt Fortschritt, Masken-Vorschau (bei Inpainting) und Ergebnisse nach rechts. |
| **■ Sofort abbrechen** | Qwen / MiniMax H3 | Sendet denselben Sofort-Abbruch an ComfyUI wie der Stopp-Knopf oben. |
| **Letztes Qwen-Bild → MiniMax H3 übernehmen** | Rechte Spalte | Übernimmt das zuletzt generierte Qwen-Bild als Startbild für MiniMax H3, leert den Qwen-VRAM (`/free`) und wechselt automatisch in den Video-Modus. |
| **✨ Prompt verbessern (KI – erkennt Startbild)** | MiniMax H3 → ② | Analysiert Startbild (und optional Endbild) lokal mit `Huihui-Qwen3-VL-4B-abliterated` und baut Stichworte zu einem englischen MiniMax-H3-Video- & Audio-Prompt aus. |
| **▶ Video + Ton generieren** | MiniMax H3 → ⑤ | Startet die MiniMax-H3-Videogenerierung (H.264 MP4 + optional Stereo-Audio) für das Startbild. |
| **Jetzt aktualisieren** | Tab Output-Viewer | Liest `/workspace/output` sofort neu ein (unabhängig vom 5-Sekunden-Timer). Die Galerie ist vertikal scrollbar und behält deinen aktuellen Zoom-Ausschnitt beim Refresh bei. |
| **Output-Viewer Zoom & Navigation** | Tab Output-Viewer | Zoomen per Mausrad, **+ / −**, **1:1** (Originalpixel), Doppelklick/Doppeltipp oder 2-Finger-Pinch; gezoomt per Ziehen verschieben (inkl. Positions-Scrollbalken). Blättern mit **◀ / ▶**, Edge-Pfeilen, Wischen (bei 100%) oder Pfeiltasten; **⛶ Vollbild** öffnet die Lightbox (`Esc`/`F`). |
| **🗑 Löschen & ⚡ Direkt löschen** | Tab Output-Viewer | Löscht das aktuell angezeigte Bild (Standard: 2-stufig mit Bestätigung; mit **⚡ Direkt löschen** ohne Rückfrage sofort). Im Accordion **Mehrere Bilder auswählen & löschen** können mehrere Bilder gesammelt entfernt werden; im Video-Accordion lassen sich `.mp4`/`.webm`-Dateien löschen. |
| **Angezeigte Bilder als ZIP packen** | Tab Output-Viewer | Packt alle aktuell angezeigten Bilder aus der Output-Galerie verlustfrei in eine herunterladbare ZIP-Datei. |

---

### Wichtige Regler
- **Denoising Strength (0.10–1.00):** `1.00` = nativer Qwen-Edit (Standard und Pflicht für Text-zu-Bild). Werte `< 0.99` (z. B. `0.45–0.75`) starten vom latent kodierten Eingabebild und erhalten vorhandene Falten, Konturen und Lichtstimmung stärker. *(Hinweis: Der Regler liegt direkt bei den Presets und bleibt beim Preset-Wechsel erhalten.)*
- **Mask Blur (0–32 px) & Mask Grow (0–24 px):** Nur im Inpainting. *Mask Grow* erweitert die Maske vorab um N Pixel; *Mask Blur* zeichnet den Rand weich für einen nahtlosen Übergang zum Originalbild.
- **Steps & CFG:** Mehr Steps = feinere Details, längere Laufzeit (mit 8-Step-Turbo-LoRA immer `8` Steps und `CFG 1.0`). Ab `CFG > 1.0` werden Negativ-Prompt und CFGNorm (bzw. CFGGuider bei H3) aktiv.
- **Seed (-1 = Zufall):** `-1` wählt für jedes Bild/Video einen neuen Zufalls-Seed. Ein fester Wert wiederholt exakt dasselbe Ergebnis zum gezielten Regler-Vergleich.
- **Anzahl Generierungen (1–8):** Erzeugt N Varianten nacheinander (VRAM-sicher).
- **Ziel-Auflösung (0 = Original):** `0` behält die volle Originalgröße; `1024` oder `1280` ist bei großen Fotos deutlich schneller und spart VRAM.
- **Fotorealismus-Boost:** Ergänzt natürliche Hautporen-/Filmgrain-Begriffe im Prompt und aktiviert den Anti-Plastik-Negativ-Prompt (ab `CFG > 1.0`).
- **Turbo-Modus (8 Steps):** Schaltet non-destruktiv auf 8 Steps / `CFG 1.0` / `euler` / `simple` + Turbo-LoRA um, ohne Prompt, Denoise oder LoRA 1 zu verändern.

---

### Tipps & Fehlerbehebung
- **Große Fotos (> 1500 px):** In den Feineinstellungen als **Ziel-Auflösung** `1024` oder `1280` wählen – deutlich schneller als `0`.
- **UI hängt oder lädt träge:** Im manuellen Modus immer das Bild **oben** unter ② hochladen (nicht mehrfach große Dateien direkt in den Editor ziehen) und bei Bedarf den Browser-Tab neu laden (`F5`) oder **Sofort stoppen** drücken.
- **Speicherfehler (CUDA OOM):** Oben rechts auf **VRAM / RAM jetzt leeren (/free)** klicken, Auflösung reduzieren oder in den Feineinstellungen das `int8`-Modell bzw. `KV-Cache = int8` wählen.

---

### Single-Session & Smartphone-Nutzung
- **Automatischer Geräte-Sync (PC ↔ Smartphone):** Alle Einstellungen, hochgeladenen Bilder, gezeichnete Masken sowie Ergebnisse werden zentral im Server unter `/workspace/.ui_state` gespeichert. Nach einem Reload oder Handy-Sperren stellt die Seite exakt diesen Stand wieder her.
- **Sperr-resistente Hintergrund-Jobs:** Generierungen laufen entkoppelt vom Browser im Server-Hintergrund. Du kannst einen Job am PC starten, den Tab schließen und am Smartphone live den Fortschritt und das fertige Ergebnis abrufen (Synchronisation alle 1,5 s).
- **Sofort-Abbruch von jedem Gerät:** **Sofort stoppen (ComfyUI)** oben rechts oder **■ Abbrechen** unterbricht laufende Jobs geräteübergreifend sofort.
- **2-Finger-Pinch-Zoom im Masken-Editor:** Auf dem Smartphone kannst du mit zwei Fingern direkt zoomen und den Bildausschnitt verschieben; ein einzelner Finger malt oder radiert. Pinselstriche werden automatisch kurz nach dem Absetzen gespeichert.
- **Display wach halten:** Über den Button **☾ Display wach halten** in der Kopfleiste bleibt der Handy-Bildschirm bei Bedarf an (sofern vom Browser unterstützt).
- **Session zurücksetzen:** Im eingeklappten Accordion **Session-Verwaltung** kannst du Eingaben und Einstellungen auf die Standardwerte zurücksetzen – `/workspace/output` bleibt dabei unangetastet.
"""

QWEN_NODE_LOAD_MASK = "16"
QWEN_NODE_IMAGE_TO_MASK = "17"
QWEN_NODE_GROW_MASK = "18"
QWEN_NODE_MASK_TO_IMAGE = "19"
QWEN_NODE_MASK_BLUR = "20"
QWEN_NODE_BLUR_TO_MASK = "21"
QWEN_NODE_COMPOSITE = "22"
QWEN_NODE_SCALE_OUT = "24"
QWEN_NODE_FLORENCE_LOADER = "30"
QWEN_NODE_FLORENCE_RUN = "31"
QWEN_NODE_FLORENCE_COORDS = "32"
QWEN_NODE_SAM2_LOADER = "33"
QWEN_NODE_SAM2_SEG = "34"
QWEN_NODE_MASK_PREVIEW = "35"

# --- MiniMax H3 · 10Eros-Max v1.0 constants ---
H3_MODEL_TURBO = "10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors"
H3_MODEL_QUALITY = "10Eros_Max_raw_v1.0_ref2va_int8.safetensors"
H3_DEFAULT_TEXT_ENCODER = "qwen3vl_32b_h3_ultra_uncensored_heretic_int8_convrot.safetensors"
H3_DEFAULT_VIDEO_VAE = "minimax_h3_video_vae_fp16.safetensors"
H3_DEFAULT_AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
H3_DEFAULT_LATENT_UPSCALER = "minimax_h3_latent_upscaler_3d_v1_bf16.safetensors"
H3_ENHANCER_MODEL_ID = os.environ.get(
    "H3_ENHANCER_MODEL_ID", "huihui-ai/Huihui-Qwen3-VL-4B-Instruct-abliterated"
)
H3_ENHANCER_MAX_SIDE = 768

H3_RUN_LABEL_WITH_AUDIO = "▶ Video + Ton generieren"
H3_RUN_LABEL_NO_AUDIO = "▶ Video (ohne Ton) generieren"

H3_VARIANT_TURBO = "⚡ Turbo (8 Steps · schnell)"
H3_VARIANT_QUALITY = "🎬 Qualität (20 Steps · besserer Ton)"

H3_TURBO_STEPS = 8
H3_TURBO_SAMPLER = "euler"
H3_TURBO_SCHEDULER = "simple"

H3_QUALITY_STEPS = 20
H3_QUALITY_SAMPLER = "res_multistep"
H3_QUALITY_SCHEDULER = "simple"

H3_SHIFT_VIDEO = 12.0
H3_SHIFT_AUDIO = 3.0
H3_TURBO_PASS2_STEPS = 4
H3_QUALITY_PASS2_STEPS = 6
H3_DEFAULT_PASS2_DENOISE = 0.30
H3_DEFAULT_FACE_FIX = True
H3_DEFAULT_FACE_RESTORE = 0.75
H3_DEFAULT_FACE_THRESH = 0.22

H3_DEFAULT_CFG = 1.0
H3_FPS = 24
H3_CANVAS_MULTIPLE = 32
H3_MAX_PIXELS = 768 * 1344
H3_MAX_PIXELS_2PASS = 1920 * 1088

H3_SAMPLER_CHOICES = ["euler", "lcm", "res_multistep", "er_sde"]
H3_SCHEDULER_CHOICES = ["simple", "sgm_uniform", "beta"]

H3_RES_480P = "480p (schnell, ~0.4 MP)"
H3_RES_720P = "720p (scharf, ~0.95 MP · empfohlen)"
H3_RES_1080P = "1080p (2-Pass HD, ~1.8 MP)"
H3_RES_CHOICES = [H3_RES_480P, H3_RES_720P, H3_RES_1080P]

H3_COND_MODE_AUTO = "Auto (Turbo: I2V · Qualität / Gesichts-Ref: Ref2VA + Start-Anker)"
H3_COND_MODE_I2V = "I2V (First/Last Frame – pixelgenaues Startbild)"
H3_COND_MODE_REF2VA_ANCHOR = "Ref2VA + Start-Anker (max. Gesichtstreue + Startbild fix)"
H3_COND_MODE_REF2VA_PURE = "Ref2VA pur (max. Gesichtstreue, freie Kamera)"
H3_COND_MODE_CHOICES = [
    H3_COND_MODE_AUTO,
    H3_COND_MODE_I2V,
    H3_COND_MODE_REF2VA_ANCHOR,
    H3_COND_MODE_REF2VA_PURE,
]
H3_REF_SIZE_CHOICES = ["max", "match"]

H3_ASPECT_AUTO = "Auto (wie Startbild)"
H3_ASPECT_16_9 = "16:9"
H3_ASPECT_9_16 = "9:16"
H3_ASPECT_1_1 = "1:1"
H3_ASPECT_CHOICES = [
    H3_ASPECT_AUTO,
    H3_ASPECT_16_9,
    H3_ASPECT_9_16,
    H3_ASPECT_1_1,
]

H3_NODE_UNET = "1"
H3_NODE_CLIP = "2"
H3_NODE_VIDEO_VAE = "3"
H3_NODE_AUDIO_VAE = "4"
H3_NODE_FIRST_FRAME = "5"
H3_NODE_LAST_FRAME = "6"
H3_NODE_I2V = "7"
H3_NODE_NEG_PROMPT = "8"
H3_NODE_GUIDER = "9"
H3_NODE_NOISE = "10"
H3_NODE_SAMPLER_SELECT = "11"
H3_NODE_SCHEDULER = "12"
H3_NODE_SAMPLER = "13"
H3_NODE_VAE_DECODE = "14"
H3_NODE_VAE_DECODE_AUDIO = "15"
H3_NODE_CREATE_VIDEO = "16"
H3_NODE_SAVE_VIDEO = "17"
H3_NODE_SHIFT = "18"
H3_NODE_REF_IMAGE = "19"
H3_NODE_ADD_GUIDE_FIRST = "20"
H3_NODE_ADD_GUIDE_LAST = "21"
H3_NODE_UPSCALER_LOAD = "22"
H3_NODE_UPSCALE = "23"
H3_NODE_I2V_P2 = "24"
H3_NODE_ADD_GUIDE_FIRST_P2 = "25"
H3_NODE_ADD_GUIDE_LAST_P2 = "26"
H3_NODE_GUIDER_P2 = "27"
H3_NODE_NOISE_P2 = "28"
H3_NODE_SCHEDULER_P2 = "29"
H3_NODE_SAMPLER_P2 = "30"

H3_REQUIRED_NODES = (
    "UNETLoader",
    "CLIPLoader",
    "VAELoader",
    "LoadImage",
    "MiniMaxH3ImageToVideo",
    "BasicGuider",
    "RandomNoise",
    "KSamplerSelect",
    "BasicScheduler",
    "SamplerCustomAdvanced",
    "VAEDecode",
    "CreateVideo",
    "SaveVideo",
)

_H3_NODE_LABELS: dict[str, str] = {
    H3_NODE_UNET: "10Eros-Max Modell laden",
    H3_NODE_SHIFT: "MiniMax H3 Sigma-Shift (12/3)",
    H3_NODE_CLIP: "Qwen3-VL-32B Ultra-Heretic (INT8 ConvRot) Text-Encoder laden",
    H3_NODE_VIDEO_VAE: "H3 Video-VAE laden",
    H3_NODE_AUDIO_VAE: "H3 Audio-VAE laden",
    H3_NODE_FIRST_FRAME: "Startbild laden",
    H3_NODE_LAST_FRAME: "Endbild laden",
    H3_NODE_REF_IMAGE: "Gesichts-Referenz laden",
    H3_NODE_I2V: "MiniMax H3 Conditioning & Latent (Pass 1)",
    H3_NODE_ADD_GUIDE_FIRST: "Startbild-Anker setzen (Pass 1)",
    H3_NODE_ADD_GUIDE_LAST: "Endbild-Anker setzen (Pass 1)",
    H3_NODE_NEG_PROMPT: "Negativ-Prompt enkodieren",
    H3_NODE_GUIDER: "Guider vorbereiten (Pass 1)",
    H3_NODE_NOISE: "Noise-Seed setzen (Pass 1)",
    H3_NODE_SAMPLER_SELECT: "Sampler wählen",
    H3_NODE_SCHEDULER: "Scheduler berechnen (Pass 1)",
    H3_NODE_SAMPLER: "Sampling Pass 1 (MiniMax H3)",
    H3_NODE_UPSCALER_LOAD: "3D-Latent-Upscaler laden",
    H3_NODE_UPSCALE: "3D-Latent-Upscale (2-Pass)",
    H3_NODE_I2V_P2: "High-Res Conditioning (Pass 2)",
    H3_NODE_ADD_GUIDE_FIRST_P2: "High-Res Startbild-Anker (Pass 2)",
    H3_NODE_ADD_GUIDE_LAST_P2: "High-Res Endbild-Anker (Pass 2)",
    H3_NODE_GUIDER_P2: "Guider vorbereiten (Pass 2)",
    H3_NODE_NOISE_P2: "Noise-Seed setzen (Pass 2)",
    H3_NODE_SCHEDULER_P2: "Scheduler berechnen (Pass 2)",
    H3_NODE_SAMPLER_P2: "Sampling Pass 2 (Detail-Refinement)",
    H3_NODE_VAE_DECODE: "Video-VAE Decode",
    H3_NODE_VAE_DECODE_AUDIO: "Audio-VAE Decode",
    H3_NODE_CREATE_VIDEO: "Video + Stereo-Ton muxen",
    H3_NODE_SAVE_VIDEO: "MP4-Export (H.264 + Ton)",
}

_CANCEL_LOCK = threading.Lock()
_CANCEL_EVENTS: dict[str, threading.Event] = {}
_BACKEND_LOCK = threading.Lock()
_LAST_ACTIVE_BACKEND: str | None = None
_SESSION_STORE: Any = None
_JOB_MANAGER: Any = None


class JobInterruptedError(RuntimeError):
    """Raised when ComfyUI terminates a prompt via /interrupt."""


def _get_cancel_event(session_id: str | None) -> threading.Event:
    """Return or create the cancellation event for a Gradio browser session."""
    key = session_id or "default"
    with _CANCEL_LOCK:
        event = _CANCEL_EVENTS.get(key)
        if event is None:
            event = threading.Event()
            _CANCEL_EVENTS[key] = event
        return event


def interrupt_comfyui(comfyui_url: str = COMFYUI_URL) -> tuple[bool, str]:
    """Clear pending ComfyUI queue items and interrupt the active execution immediately."""
    try:
        q_resp = requests.post(
            f"{comfyui_url}/queue",
            json={"clear": True},
            timeout=5,
        )
        q_resp.raise_for_status()
        i_resp = requests.post(
            f"{comfyui_url}/interrupt",
            json={},
            timeout=5,
        )
        i_resp.raise_for_status()
        return True, "ComfyUI /interrupt + Queue-Clear erfolgreich gesendet."
    except requests.RequestException as exc:
        return False, str(exc)


def request_cancel(
    session_id: str | None = None, comfyui_url: str = COMFYUI_URL
) -> str:
    """Immediately interrupt the active ComfyUI job and stop any running batch series."""
    mgr = _JOB_MANAGER
    if mgr is not None:
        return mgr.request_cancel(comfyui_url=comfyui_url)
    _get_cancel_event(session_id)
    with _CANCEL_LOCK:
        for ev in _CANCEL_EVENTS.values():
            ev.set()
    ok, msg = interrupt_comfyui(comfyui_url)
    if ok:
        return "Sofort-Abbruch an ComfyUI gesendet (/interrupt + Queue geleert) – laufender Step wird umgehend unterbrochen..."
    return f"Abbruch-Signal lokal gesetzt, aber ComfyUI /interrupt fehlgeschlagen ({msg})."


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
    """Map UI profile selection to its underlying ComfyUI model family ('qwen' or 'h3')."""
    return "h3" if model_choice == MODEL_H3 else "qwen"


def _load_face_fix_module() -> Any:
    """Lazily import sibling webui/face_fix.py regardless of sys.path."""
    import importlib.util
    import sys

    mod_name = "webui_face_fix_runtime"
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing
    ff_path = Path(__file__).resolve().parent / "face_fix.py"
    if not ff_path.is_file():
        raise RuntimeError(f"Face-Fix Modul fehlt: {ff_path}")
    spec = importlib.util.spec_from_file_location(mod_name, ff_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Face-Fix Modul konnte nicht geladen werden: {ff_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def _resolve_face_fix_output_path(filename: str) -> Path:
    """Prefer OUTPUT_DIR/video for Live Viewer visibility, falling back to GRADIO_TEMP_DIR."""
    target_dir = OUTPUT_DIR / "video"
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        probe = target_dir / filename
        if os.access(target_dir, os.W_OK):
            return probe
    except OSError:
        pass
    GRADIO_TEMP_DIR.mkdir(parents=True, exist_ok=True)
    return GRADIO_TEMP_DIR / filename


def on_model_change(
    selected_model: str,
    prev_model: str | None = None,
    qwen_mode: str = QWEN_MODE_STANDARD,
) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any, str, str]:
    """Switch visible UI panels between Qwen-Image-2.1 and MiniMax H3 with smart VRAM free."""
    is_h3 = selected_model == MODEL_H3
    show_mask_preview = (not is_h3) and (qwen_mode != QWEN_MODE_STANDARD)

    if _SESSION_STORE is not None:
        _SESSION_STORE.update_settings(model_select=selected_model)

    prev_family = _model_family(prev_model or MODEL_QWEN)
    next_family = _model_family(selected_model)
    job_running = _JOB_MANAGER is not None and _JOB_MANAGER.is_running()

    if prev_family != next_family:
        if job_running:
            status = (
                f"Ansicht gewechselt: {selected_model}\n"
                "Hinweis: Laufender Hintergrund-Job aktiv – VRAM wurde NICHT geleert."
            )
        else:
            ok, free_msg = free_comfyui_vram()
            prefix = "Modell gewechselt" if ok else "Modell gewechselt (VRAM-Unload Warnung)"
            status = f"{prefix}: {selected_model}\n{free_msg}"
    else:
        status = f"Aktives Modell: {selected_model}"

    if _JOB_MANAGER is not None and not job_running:
        _JOB_MANAGER.set_status(status, persist=True)

    return (
        gr.update(visible=not is_h3),
        gr.update(visible=is_h3),
        gr.update(visible=not is_h3),
        gr.update(visible=not is_h3),
        gr.update(visible=show_mask_preview),
        gr.update(visible=not is_h3),
        gr.update(visible=is_h3),
        gr.update(visible=is_h3),
        selected_model,
        status,
    )


def on_qwen_mode_change(mode: str) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Switch Qwen-Image-2.1 input/masking controls across Standard, Prompt-Inpaint, and Manual-Inpaint."""
    if _SESSION_STORE is not None:
        _SESSION_STORE.update_settings(qwen_mode=mode)
    is_prompt = mode == QWEN_MODE_INPAINT_PROMPT
    is_manual = mode == QWEN_MODE_INPAINT_MANUAL
    is_inpaint = is_prompt or is_manual
    return (
        gr.update(visible=True),
        gr.update(visible=not is_manual),
        gr.update(visible=is_prompt),
        gr.update(visible=is_manual),
        gr.update(visible=is_inpaint),
        gr.update(visible=is_inpaint),
    )


def send_qwen_image_to_video(
    last_qwen_img: Image.Image | None = None,
) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any, Any, Any, Any, str]:
    """Transfer the last generated Qwen image to MiniMax H3 start image and switch mode."""
    source_img: Image.Image | None = None
    if _SESSION_STORE is not None:
        snap = _SESSION_STORE.get_snapshot()
        latest_path = snap["outputs"].get("latest_qwen_image_path")
        if latest_path and Path(latest_path).is_file():
            try:
                with Image.open(latest_path) as im:
                    source_img = im.convert("RGB").copy()
            except OSError:
                source_img = None
    if source_img is None and last_qwen_img is not None:
        source_img = last_qwen_img.convert("RGB").copy()

    if source_img is None:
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
            gr.update(),
            gr.update(),
            "Kein Qwen-Bild vorhanden – bitte zuerst ein Bild mit Qwen-Image-2.1 generieren.",
        )

    if _SESSION_STORE is not None:
        _SESSION_STORE.save_input_image("h3_image", source_img)
        _SESSION_STORE.update_settings(model_select=MODEL_H3)

    job_running = _JOB_MANAGER is not None and _JOB_MANAGER.is_running()
    if job_running:
        status = (
            "Bild übernommen → MiniMax H3\n"
            "Hinweis: Laufender Hintergrund-Job aktiv – VRAM wurde NICHT geleert."
        )
    else:
        ok, free_msg = free_comfyui_vram()
        prefix = "Bild übernommen → MiniMax H3" if ok else "Bild übernommen (VRAM-Warnung)"
        status = f"{prefix}\n{free_msg}\nJetzt Video- & Audio-Prompt eingeben und 'Video + Ton generieren' klicken."

    if _JOB_MANAGER is not None and not job_running:
        _JOB_MANAGER.set_status(status, persist=True)

    return (
        gr.update(value=MODEL_H3),
        gr.update(value=source_img),
        gr.update(visible=False),
        gr.update(visible=True),
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=True),
        gr.update(visible=True),
        MODEL_H3,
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


def scan_qwen_loras(loras_dir: Path = LORAS_DIR) -> list[str]:
    """Return available LoRAs for Qwen-Image-2.1."""
    return scan_loras(loras_dir)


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
    """Refresh Qwen LoRA dropdown choices from disk while preserving valid selections."""
    choices = scan_qwen_loras()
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
    if _SESSION_STORE is not None:
        _SESSION_STORE.update_settings(qwen_unet=unet_name)
    job_running = _JOB_MANAGER is not None and _JOB_MANAGER.is_running()
    if job_running:
        return (
            f"Qwen-Modell gespeichert: {unet_name}\n"
            "Hinweis: Laufender Hintergrund-Job aktiv – VRAM wurde NICHT geleert."
        )
    ok, free_msg = free_comfyui_vram()
    prefix = "Qwen-Modell gewechselt" if ok else "Qwen-Modell gewechselt (VRAM-Warnung)"
    status = f"{prefix}: {unet_name}\n{free_msg}"
    if _JOB_MANAGER is not None:
        _JOB_MANAGER.set_status(status, persist=True)
    return status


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
    current_denoise: float | None = None,
) -> tuple[Any, ...]:
    """Apply Turbo, turbonu, nacktscanner, nacktscanner quality, Quality Breast more real sag, transbikini, or Max-Quality preset for Qwen-Image-2.1."""
    denoise_val = (
        QWEN_DEFAULT_DENOISE
        if current_denoise is None
        else max(0.10, min(1.0, float(current_denoise)))
    )
    choices = scan_qwen_loras()
    omni = QWEN_DEFAULT_LORA if QWEN_DEFAULT_LORA in choices else "None"
    turbo = QWEN_TURBO_LORA if QWEN_TURBO_LORA in choices else "None"

    if preset == "turbonu":
        unets = scan_qwen_unets()
        bf16_unet = QWEN_UNET_BF16 if QWEN_UNET_BF16 in unets else unets[0]
        status = (
            f"Preset aktiv: turbonu (BF16, 8 Steps, CFG 1.0, Denoise {denoise_val:.2f}, Omni 1.0 + 8-Step Turbo 1.0, "
            "euler/simple, Fotorealismus-Boost an, Originalgröße, 5 Varianten/Bild, Prompt vorbelegt). "
            "Für Bulk einfach mehrere Bilder im Bulk-Feld hochladen."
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
            gr.Dropdown(choices=unets, value=bf16_unet),
            gr.update(value=QWEN_TURBONU_PROMPT),
            gr.update(value="default"),
            gr.update(value=5),
            gr.update(),
            gr.update(value=True),
            status,
        )

    if preset == "nacktscanner":
        unets = scan_qwen_unets()
        bf16_unet = QWEN_UNET_BF16 if QWEN_UNET_BF16 in unets else unets[0]
        status = (
            f"Preset aktiv: nacktscanner (BF16, 8 Steps, CFG 1.0, Denoise {denoise_val:.2f}, Omni 1.0 + 8-Step Turbo 1.0, "
            "euler/simple, Fotorealismus-Boost an, Auflösung 1280, 2 Varianten/Bild, Prompt vorbelegt). "
            "Für Bulk einfach mehrere Bilder im Bulk-Feld hochladen."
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
            gr.update(value=1280),
            gr.Dropdown(choices=unets, value=bf16_unet),
            gr.update(value=QWEN_NACKTSCANNER_PROMPT),
            gr.update(value="default"),
            gr.update(value=2),
            gr.update(),
            gr.update(value=True),
            status,
        )

    if preset == "nacktscanner_quality":
        unets = scan_qwen_unets()
        bf16_unet = QWEN_UNET_BF16 if QWEN_UNET_BF16 in unets else unets[0]
        status = (
            f"Preset aktiv: nacktscanner quality (BF16, 26 Steps, CFG 5.0 + CFGNorm 1.0, Denoise {denoise_val:.2f}, Omni LoRA 1.0, "
            "res_multistep/simple, Fotorealismus-Boost aus, Auflösung 1280, 2 Varianten/Bild, Prompt vorbelegt). "
            "Für Bulk einfach mehrere Bilder im Bulk-Feld hochladen."
        )
        return (
            gr.Dropdown(choices=choices, value=omni),
            gr.update(value=1.0),
            gr.Dropdown(choices=choices, value="None"),
            gr.update(value=1.0),
            gr.update(value=26),
            gr.update(value=5.0),
            gr.update(value="res_multistep"),
            gr.update(value="simple"),
            gr.update(value=1.0),
            gr.update(value=False),
            gr.update(value=QWEN_REALISM_NEG_DEFAULT),
            gr.update(value=1280),
            gr.Dropdown(choices=unets, value=bf16_unet),
            gr.update(value=QWEN_NACKTSCANNER_PROMPT),
            gr.update(value="default"),
            gr.update(value=2),
            gr.update(),
            gr.update(value=False),
            status,
        )

    if preset == "quality_breast_more_real_sag":
        unets = scan_qwen_unets()
        bf16_unet = QWEN_UNET_BF16 if QWEN_UNET_BF16 in unets else unets[0]
        status = (
            f"Preset aktiv: Quality Breast more real sag (BF16, 26 Steps, CFG 3.5 + CFGNorm 1.0, Denoise {denoise_val:.2f}, Omni LoRA 1.0, "
            "res_multistep/simple, Fotorealismus-Boost aus, Auflösung 1280, 2 Varianten/Bild, Prompt vorbelegt). "
            "Für Bulk einfach mehrere Bilder im Bulk-Feld hochladen."
        )
        return (
            gr.Dropdown(choices=choices, value=omni),
            gr.update(value=1.0),
            gr.Dropdown(choices=choices, value="None"),
            gr.update(value=1.0),
            gr.update(value=26),
            gr.update(value=3.5),
            gr.update(value="res_multistep"),
            gr.update(value="simple"),
            gr.update(value=1.0),
            gr.update(value=False),
            gr.update(value=QWEN_REALISM_NEG_DEFAULT),
            gr.update(value=1280),
            gr.Dropdown(choices=unets, value=bf16_unet),
            gr.update(value=QWEN_BREAST_SAG_PROMPT),
            gr.update(value="default"),
            gr.update(value=2),
            gr.update(),
            gr.update(value=False),
            status,
        )

    if preset == "transbikini":
        unets = scan_qwen_unets()
        bf16_unet = QWEN_UNET_BF16 if QWEN_UNET_BF16 in unets else unets[0]
        status = (
            f"Preset aktiv: transbikini (BF16, 8 Steps, CFG 1.0, Denoise {denoise_val:.2f}, Omni 1.0 + 8-Step Turbo 1.0, "
            "euler/simple, Fotorealismus-Boost an, Auflösung 1280, 2 Varianten/Bild, Prompt vorbelegt). "
            "Für Bulk einfach mehrere Bilder im Bulk-Feld hochladen."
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
            gr.update(value=1280),
            gr.Dropdown(choices=unets, value=bf16_unet),
            gr.update(value=QWEN_TRANSBIKINI_PROMPT),
            gr.update(value="default"),
            gr.update(value=2),
            gr.update(),
            gr.update(value=True),
            status,
        )

    if preset == "turbo":
        status = (
            f"Preset aktiv: Turbo Realismus (8 Steps, CFG 1.0, Denoise {denoise_val:.2f}, Omni LoRA 1.0 + 8-Step Turbo LoRA 1.0, "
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
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(value=True),
            status,
        )

    unets = scan_qwen_unets()
    bf16_unet = QWEN_UNET_BF16 if QWEN_UNET_BF16 in unets else unets[0]
    status = (
        f"Preset aktiv: Max-Qualität (BF16, 26 Steps, CFG 3.5 + CFGNorm 1.0, Denoise {denoise_val:.2f}, Omni LoRA 0.80, "
        "Sampler res_multistep / simple, Fotorealismus-Boost aus, Auflösung 1280, 2 Varianten/Bild, Prompt vorbelegt)."
    )
    return (
        gr.Dropdown(choices=choices, value=omni),
        gr.update(value=0.80),
        gr.Dropdown(choices=choices, value="None"),
        gr.update(value=1.0),
        gr.update(value=26),
        gr.update(value=3.5),
        gr.update(value="res_multistep"),
        gr.update(value="simple"),
        gr.update(value=1.0),
        gr.update(value=False),
        gr.update(value=QWEN_REALISM_NEG_DEFAULT),
        gr.update(value=1280),
        gr.Dropdown(choices=unets, value=bf16_unet),
        gr.update(value=QWEN_TURBONU_PROMPT),
        gr.update(value="default"),
        gr.update(value=2),
        gr.update(),
        gr.update(value=False),
        status,
    )


def _resolve_qwen_turbo_params(
    turbo_enabled: bool,
) -> tuple[list[str], str, float, int, float, str, str]:
    """Resolve Qwen 8-Step Turbo vs. 35-Step Quality parameters without touching prompt, denoise, or LoRA 1."""
    choices = scan_qwen_loras()
    if turbo_enabled:
        turbo_lora = QWEN_TURBO_LORA if QWEN_TURBO_LORA in choices else "None"
        turbo_strength = 1.0 if turbo_lora != "None" else 0.0
        return (
            choices,
            turbo_lora,
            turbo_strength,
            QWEN_TURBO_STEPS,
            QWEN_TURBO_CFG,
            QWEN_TURBO_SAMPLER,
            QWEN_TURBO_SCHEDULER,
        )
    return (
        choices,
        "None",
        1.0,
        QWEN_DEFAULT_STEPS,
        QWEN_DEFAULT_CFG,
        QWEN_DEFAULT_SAMPLER,
        QWEN_DEFAULT_SCHEDULER,
    )


def toggle_qwen_turbo(turbo_enabled: bool) -> tuple[Any, ...]:
    """Toggle 8-Step Turbo mode in Qwen Edit without changing prompt, denoise, or LoRA 1."""
    choices, turbo_lora, turbo_strength, steps, cfg, sampler, scheduler = (
        _resolve_qwen_turbo_params(bool(turbo_enabled))
    )
    if turbo_enabled:
        warn = (
            ""
            if turbo_lora != "None"
            else f" (Hinweis: {QWEN_TURBO_LORA} nicht gefunden!)"
        )
        status = (
            f"Turbo-Modus (8 Steps) aktiviert: {steps} Steps, CFG {cfg:.1f}, "
            f"{sampler}/{scheduler}, LoRA 2: {turbo_lora} ({turbo_strength:.1f}){warn}. "
            "Prompt, Denoise & LoRA 1 bleiben unverändert."
        )
    else:
        status = (
            f"Turbo-Modus deaktiviert (Qualität: {steps} Steps, CFG {cfg:.1f}, "
            f"{sampler}/{scheduler}, LoRA 2: None). Prompt, Denoise & LoRA 1 bleiben unverändert."
        )
    return (
        gr.Dropdown(choices=choices, value=turbo_lora),
        gr.update(value=turbo_strength),
        gr.update(value=steps),
        gr.update(value=cfg),
        gr.update(value=sampler),
        gr.update(value=scheduler),
        status,
    )


def h3_align_frame_count(duration_s: float, fps: int = H3_FPS) -> int:
    """Snap duration (seconds @ 24fps) up to MiniMax H3's 17k+5 frame grid."""
    n = max(5, round(float(duration_s) * fps))
    while n % 17 != 5:
        n += 1
    return int(n)


def _normalize_h3_resolution(value: Any) -> str:
    """Map current and legacy MiniMax H3 resolution labels to the current constants."""
    text = str(value or "").strip()
    if text in H3_RES_CHOICES:
        return text
    low = text.lower()
    if "1080p" in low:
        return H3_RES_1080P
    if "480p" in low:
        return H3_RES_480P
    if "720p" in low:
        return H3_RES_720P
    return H3_RES_720P


def _normalize_h3_cond_mode(value: Any) -> str:
    """Validate and normalize the MiniMax H3 conditioning mode dropdown value."""
    text = str(value or "").strip()
    if text in H3_COND_MODE_CHOICES:
        return text
    return H3_COND_MODE_AUTO


def resolve_h3_cond_mode(
    cond_mode: str, is_quality: bool, has_ref_image: bool
) -> str:
    """Resolve UI conditioning selector to internal mode: 'i2v', 'ref2va_anchor', or 'ref2va_pure'."""
    norm = _normalize_h3_cond_mode(cond_mode)
    if norm == H3_COND_MODE_I2V:
        return "i2v"
    if norm == H3_COND_MODE_REF2VA_ANCHOR:
        return "ref2va_anchor"
    if norm == H3_COND_MODE_REF2VA_PURE:
        return "ref2va_pure"
    if is_quality or has_ref_image:
        return "ref2va_anchor"
    return "i2v"


def _h3_sigma_to_basic_denoise(
    target_sigma: float, shift_video: float = H3_SHIFT_VIDEO
) -> float:
    """Invert flow-matching shift sigma(t) = s*t / (1 + (s-1)*t) so BasicScheduler starts at target_sigma."""
    s = max(0.05, min(0.95, float(target_sigma)))
    sv = max(1.0, float(shift_video))
    return max(0.005, min(1.0, s / (sv - (sv - 1.0) * s)))


def _format_h3_ref2va_prompt(prompt: str, has_extra_ref: bool) -> str:
    """Prefix explicit <Picture 1>/<Picture 2> identity binding for MiniMaxH3ReferenceToVideo."""
    text = (prompt or "").strip()
    if "<picture 1>" in text.lower():
        return text
    if has_extra_ref:
        prefix = (
            "Using the scene from <Picture 1> while strictly preserving the exact "
            "face and identity of the person in <Picture 2>. "
        )
    else:
        prefix = "Using the exact person, face, and appearance from <Picture 1>. "
    return f"{prefix}{text}" if text else prefix.strip()


def _h3_aspect_ratio(image: Image.Image | None, aspect_preset: str) -> float:
    """Compute target width/height ratio from preset or input image."""
    if aspect_preset == H3_ASPECT_9_16:
        return 9.0 / 16.0
    if aspect_preset == H3_ASPECT_1_1:
        return 1.0
    if aspect_preset == H3_ASPECT_16_9:
        return 16.0 / 9.0
    if image is not None and image.size[0] > 0 and image.size[1] > 0:
        return image.size[0] / image.size[1]
    return 16.0 / 9.0


def _h3_round_dims(
    ratio: float, short_edge: float, max_pixels: int, max_dim: int = 1344
) -> tuple[int, int]:
    """Compute (width, height) divisible by 32 within pixel budget and dimension bounds."""
    if ratio >= 1.0:
        w, h = short_edge * ratio, float(short_edge)
    else:
        w, h = float(short_edge), short_edge / ratio

    if w * h > max_pixels:
        scale = math.sqrt(max_pixels / (w * h))
        w *= scale
        h *= scale

    def _round_mult(val: float) -> int:
        rounded = int(round(val / H3_CANVAS_MULTIPLE) * H3_CANVAS_MULTIPLE)
        return max(256, min(max_dim, rounded))

    return _round_mult(w), _round_mult(h)


def compute_h3_dimensions(
    image: Image.Image | None,
    resolution_preset: str,
    aspect_preset: str,
) -> tuple[int, int]:
    """Compute single-pass (width, height) divisible by 32 within MiniMax H3 native canvas limits."""
    norm_res = _normalize_h3_resolution(resolution_preset)
    ratio = _h3_aspect_ratio(image, aspect_preset)
    short_edge = 480.0 if norm_res == H3_RES_480P else 720.0
    return _h3_round_dims(ratio, short_edge, H3_MAX_PIXELS, max_dim=1344)


def compute_h3_two_pass_dimensions(
    image: Image.Image | None,
    resolution_preset: str,
    aspect_preset: str,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Compute ((w1, h1), (w2, h2)) divisible by 32 for 2-pass MiniMax H3 3D latent upscaling."""
    norm_res = _normalize_h3_resolution(resolution_preset)
    ratio = _h3_aspect_ratio(image, aspect_preset)
    if norm_res == H3_RES_1080P:
        p1 = _h3_round_dims(ratio, 640.0, 640 * 1120, max_dim=1344)
        p2 = _h3_round_dims(ratio, 1088.0, H3_MAX_PIXELS_2PASS, max_dim=1920)
    else:
        # Both 480p and 720p targets start at 480p (~0.4 MP) and refine at 720p (~0.95 MP)
        p1 = _h3_round_dims(ratio, 480.0, H3_MAX_PIXELS, max_dim=1344)
        p2 = _h3_round_dims(ratio, 720.0, H3_MAX_PIXELS, max_dim=1344)
    if p2 == p1:
        p2 = (
            min(1920, p1[0] + H3_CANVAS_MULTIPLE),
            min(1920, p1[1] + H3_CANVAS_MULTIPLE),
        )
    return p1, p2


def _h3_node_inputs(schema: dict[str, Any]) -> dict[str, Any]:
    """Return merged required+optional input specs for an /object_info node schema."""
    inp = schema.get("input", {})
    merged: dict[str, Any] = {}
    for bucket in ("required", "optional"):
        block = inp.get(bucket)
        if isinstance(block, dict):
            merged.update(block)
    return merged


def _h3_pick(options: list[Any], preferred: str, keywords: tuple[str, ...]) -> str:
    """Pick preferred option or best keyword match from ComfyUI combo options."""
    str_opts = [str(o) for o in options]
    if preferred in str_opts:
        return preferred
    for opt in str_opts:
        low = opt.lower()
        if all(k in low for k in keywords):
            return opt
    for opt in str_opts:
        low = opt.lower()
        if any(k in low for k in keywords):
            return opt
    return str_opts[0] if str_opts else preferred


def _h3_dynamic_combo_subinputs(spec: Any, selected_key: str) -> dict[str, Any]:
    """Return merged required+optional sub-inputs for a selected DYNAMIC_COMBO / COMFY_DYNAMICCOMBO_V3 option."""
    if not isinstance(spec, (list, tuple)) or len(spec) < 2:
        return {}
    if spec[0] not in ("DYNAMIC_COMBO", "COMFY_DYNAMICCOMBO_V3") or not isinstance(spec[1], dict):
        return {}
    for item in spec[1].get("options", []):
        if isinstance(item, dict) and str(item.get("key")) == str(selected_key):
            sub_inp = item.get("inputs", {})
            merged: dict[str, Any] = {}
            for bucket in ("required", "optional"):
                block = sub_inp.get(bucket)
                if isinstance(block, dict):
                    merged.update(block)
            return merged
    return {}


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
    if first in ("DYNAMIC_COMBO", "COMFY_DYNAMICCOMBO_V3") and len(spec) >= 2 and isinstance(spec[1], dict):
        opts = spec[1].get("options")
        if isinstance(opts, list):
            return [o.get("key") for o in opts if isinstance(o, dict) and "key" in o]
    return None


def _assert_inputs_known(
    prompt_graph: dict[str, Any], object_info: dict[str, Any]
) -> list[str]:
    """Verify every input key in prompt_graph exists in its node's /object_info schema."""
    errors: list[str] = []
    for node_id, node in prompt_graph.items():
        if not isinstance(node, dict):
            continue
        class_type = node.get("class_type")
        if not class_type or class_type not in object_info:
            continue
        inputs = node.get("inputs", {})
        if not isinstance(inputs, dict):
            continue
        all_specs = _h3_node_inputs(object_info[class_type])
        for input_name in inputs:
            base_name = input_name.split(".", 1)[0]
            if base_name not in all_specs:
                errors.append(
                    f"Node '{node_id}' ({class_type}): unbekannter Input '{input_name}'."
                )
                continue
            if "." in input_name:
                base_spec = all_specs[base_name]
                if isinstance(base_spec, (list, tuple)) and base_spec and base_spec[0] in ("DYNAMIC_COMBO", "COMFY_DYNAMICCOMBO_V3"):
                    sub_key = input_name.split(".", 1)[1]
                    selected = str(inputs.get(base_name, ""))
                    sub_specs = _h3_dynamic_combo_subinputs(base_spec, selected)
                    if sub_key not in sub_specs:
                        errors.append(
                            f"Node '{node_id}' ({class_type}): unbekannter Dynamic-Input '{input_name}' für Auswahl {selected!r}."
                        )
    return errors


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


def _attach_florence_sam2_mask_nodes(
    prompt_graph: dict[str, Any],
    mask_prompt: str,
    mask_index: str = "",
) -> None:
    """Attach verified Florence-2 phrase-grounding + SAM2 segmentation nodes (30..34)."""
    clean_prompt = (mask_prompt or "").strip()
    if not clean_prompt:
        raise ValueError("Bitte einen Masken-Prompt eingeben (z. B. 'clothing' oder 'dress').")

    prompt_graph[QWEN_NODE_FLORENCE_LOADER] = {
        "class_type": "DownloadAndLoadFlorence2Model",
        "inputs": {
            "model": QWEN_FLORENCE_MODEL,
            "precision": "bf16",
            "convert_to_safetensors": False,
        },
        "_meta": {"title": "Load Florence-2 Model"},
    }
    prompt_graph[QWEN_NODE_FLORENCE_RUN] = {
        "class_type": "Florence2Run",
        "inputs": {
            "image": [QWEN_NODE_LOAD_IMAGE, 0],
            "florence2_model": [QWEN_NODE_FLORENCE_LOADER, 0],
            "text_input": clean_prompt,
            "task": "caption_to_phrase_grounding",
            "fill_mask": True,
            "keep_model_loaded": False,
            "max_new_tokens": 1024,
            "num_beams": 3,
            "do_sample": False,
            "output_mask_select": "",
            "seed": 1,
        },
        "_meta": {"title": "Florence-2 Phrase Grounding"},
    }
    prompt_graph[QWEN_NODE_FLORENCE_COORDS] = {
        "class_type": "Florence2toCoordinates",
        "inputs": {
            "data": [QWEN_NODE_FLORENCE_RUN, 3],
            "index": (mask_index or "").strip(),
            "batch": False,
        },
        "_meta": {"title": "Florence-2 to SAM2 BBoxes"},
    }
    prompt_graph[QWEN_NODE_SAM2_LOADER] = {
        "class_type": "DownloadAndLoadSAM2Model",
        "inputs": {
            "model": QWEN_SAM2_MODEL,
            "segmentor": "single_image",
            "device": "cuda",
            "precision": "bf16",
        },
        "_meta": {"title": "Load SAM2.1 Model"},
    }
    prompt_graph[QWEN_NODE_SAM2_SEG] = {
        "class_type": "Sam2Segmentation",
        "inputs": {
            "sam2_model": [QWEN_NODE_SAM2_LOADER, 0],
            "image": [QWEN_NODE_LOAD_IMAGE, 0],
            "keep_model_loaded": False,
            "bboxes": [QWEN_NODE_FLORENCE_COORDS, 1],
            "individual_objects": True,
        },
        "_meta": {"title": "SAM2 Segmentation"},
    }


def _configure_mask_grow_blur_preview(
    prompt_graph: dict[str, Any],
    mask_source_ref: list[Any],
    mask_blur: int,
    mask_grow: int,
) -> list[Any]:
    """Configure GrowMask + optional ImageBlur + PreviewImage (35) and return final MASK ref."""
    prompt_graph[QWEN_NODE_GROW_MASK] = {
        "class_type": "GrowMask",
        "inputs": {
            "mask": mask_source_ref,
            "expand": max(0, int(mask_grow)),
            "tapered_corners": True,
        },
        "_meta": {"title": "Grow Mask"},
    }
    prompt_graph[QWEN_NODE_MASK_TO_IMAGE] = {
        "class_type": "MaskToImage",
        "inputs": {"mask": [QWEN_NODE_GROW_MASK, 0]},
        "_meta": {"title": "Mask To Image (For Feather Blur / Preview)"},
    }

    used_blur = int(mask_blur)
    if used_blur <= 0:
        prompt_graph.pop(QWEN_NODE_MASK_BLUR, None)
        prompt_graph.pop(QWEN_NODE_BLUR_TO_MASK, None)
        final_mask_ref: list[Any] = [QWEN_NODE_GROW_MASK, 0]
        preview_src_ref: list[Any] = [QWEN_NODE_MASK_TO_IMAGE, 0]
    else:
        blur_px = max(1, min(31, used_blur))
        sigma = round(max(0.1, min(10.0, blur_px / 3.0)), 1)
        prompt_graph[QWEN_NODE_MASK_BLUR] = {
            "class_type": "ImageBlur",
            "inputs": {
                "image": [QWEN_NODE_MASK_TO_IMAGE, 0],
                "blur_radius": blur_px,
                "sigma": sigma,
            },
            "_meta": {"title": "Mask Feather Blur"},
        }
        prompt_graph[QWEN_NODE_BLUR_TO_MASK] = {
            "class_type": "ImageToMask",
            "inputs": {
                "image": [QWEN_NODE_MASK_BLUR, 0],
                "channel": "red",
            },
            "_meta": {"title": "Blurred Image To Mask"},
        }
        final_mask_ref = [QWEN_NODE_BLUR_TO_MASK, 0]
        preview_src_ref = [QWEN_NODE_MASK_BLUR, 0]

    prompt_graph[QWEN_NODE_MASK_PREVIEW] = {
        "class_type": "PreviewImage",
        "inputs": {"images": preview_src_ref},
        "_meta": {"title": "Mask Preview"},
    }
    return final_mask_ref


def build_qwen_auto_mask_preview_graph(
    uploaded_image_name: str,
    mask_prompt: str,
    mask_index: str = "",
    mask_blur: int = QWEN_DEFAULT_MASK_BLUR,
    mask_grow: int = QWEN_DEFAULT_MASK_GROW,
) -> dict[str, Any]:
    """Build a standalone Florence-2 + SAM2 + Grow/Blur PreviewImage graph for fast mask testing."""
    prompt_graph: dict[str, Any] = {
        QWEN_NODE_LOAD_IMAGE: {
            "class_type": "LoadImage",
            "inputs": {"image": uploaded_image_name},
            "_meta": {"title": "Load Primary Image"},
        }
    }
    _attach_florence_sam2_mask_nodes(prompt_graph, mask_prompt, mask_index)
    _configure_mask_grow_blur_preview(
        prompt_graph,
        [QWEN_NODE_SAM2_SEG, 0],
        mask_blur=mask_blur,
        mask_grow=mask_grow,
    )
    prompt_graph.pop(QWEN_NODE_BLUR_TO_MASK, None)
    return prompt_graph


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
    denoise: float = QWEN_DEFAULT_DENOISE,
    resolution: int = QWEN_DEFAULT_RESOLUTION,
    cache_dtype: str = "default",
    orig_width: int | None = None,
    orig_height: int | None = None,
    ref_width: int | None = None,
    ref_height: int | None = None,
    inpaint_mode: str = QWEN_MODE_STANDARD,
    uploaded_mask_name: str | None = None,
    mask_prompt: str = "",
    mask_index: str = "",
    mask_blur: int = QWEN_DEFAULT_MASK_BLUR,
    mask_grow: int = QWEN_DEFAULT_MASK_GROW,
) -> dict[str, Any]:
    """Build a Qwen-Image-2.1 ComfyUI API graph with optional Prompt or Manual Inpainting + Stitch-Back."""
    prompt_graph = copy.deepcopy(template)

    prompt_graph[QWEN_NODE_UNET_LOADER]["inputs"]["unet_name"] = unet_name
    prompt_graph[QWEN_NODE_UNET_LOADER]["inputs"]["weight_dtype"] = "default"

    text_encode_inputs = prompt_graph[QWEN_NODE_TEXT_ENCODE]["inputs"]
    text_encode_inputs.pop("images.image_1", None)
    text_encode_inputs.pop("images.image_2", None)

    is_inpaint = inpaint_mode in (QWEN_MODE_INPAINT_PROMPT, QWEN_MODE_INPAINT_MANUAL)
    used_denoise = max(0.05, min(1.0, float(denoise)))
    used_resolution = max(0, int(resolution))
    use_img2img_latent = bool(uploaded_image_name) and used_denoise < 0.99

    if is_inpaint:
        if not uploaded_image_name:
            raise ValueError("Inpainting benötigt ein Eingabebild (<image1>).")
        if not orig_width or not orig_height or int(orig_width) <= 0 or int(orig_height) <= 0:
            raise ValueError(
                "Inpainting benötigt gültige Bildabmessungen (orig_width, orig_height)."
            )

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
    text_encode_inputs["resolution"] = used_resolution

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

    need_work_scale = is_inpaint or use_img2img_latent
    if need_work_scale:
        if not orig_width or not orig_height or int(orig_width) <= 0 or int(orig_height) <= 0:
            raise ValueError(
                "Img2Img-Denoising (< 1.00) benötigt gültige Bildabmessungen (orig_width, orig_height)."
            )
        work_w, work_h = compute_qwen_work_dimensions(
            int(orig_width), int(orig_height), used_resolution
        )
        prompt_graph[QWEN_NODE_SCALE_WORK] = {
            "class_type": "ImageScale",
            "inputs": {
                "image": [QWEN_NODE_LOAD_IMAGE, 0],
                "upscale_method": "lanczos",
                "width": work_w,
                "height": work_h,
                "crop": "disabled",
            },
            "_meta": {"title": "Scale Primary Image to Working Resolution (Multiple of 32)"},
        }
        text_encode_inputs["images.image_1"] = [QWEN_NODE_SCALE_WORK, 0]
        text_encode_inputs["resolution"] = 0

        if (
            uploaded_ref_image_name
            and used_resolution > 0
            and ref_width
            and ref_height
            and int(ref_width) > 0
            and int(ref_height) > 0
        ):
            ref_w_work, ref_h_work = compute_qwen_work_dimensions(
                int(ref_width), int(ref_height), used_resolution
            )
            prompt_graph[QWEN_NODE_SCALE_REF] = {
                "class_type": "ImageScale",
                "inputs": {
                    "image": [QWEN_NODE_LOAD_REF_IMAGE, 0],
                    "upscale_method": "lanczos",
                    "width": ref_w_work,
                    "height": ref_h_work,
                    "crop": "disabled",
                },
                "_meta": {"title": "Scale Reference Image to Working Resolution"},
            }
            text_encode_inputs["images.image_2"] = [QWEN_NODE_SCALE_REF, 0]

    if use_img2img_latent:
        prompt_graph[QWEN_NODE_VAE_ENCODE] = {
            "class_type": "VAEEncode",
            "inputs": {
                "pixels": [QWEN_NODE_SCALE_WORK, 0],
                "vae": [QWEN_NODE_VAE_LOADER, 0],
            },
            "_meta": {"title": "VAE Encode Primary Image (Img2Img Latent)"},
        }
        ks_inputs["latent_image"] = [QWEN_NODE_VAE_ENCODE, 0]
        ks_inputs["denoise"] = used_denoise
    else:
        ks_inputs["latent_image"] = [QWEN_NODE_TEXT_ENCODE, 2]
        ks_inputs["denoise"] = 1.0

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

    if is_inpaint:
        if inpaint_mode == QWEN_MODE_INPAINT_PROMPT:
            _attach_florence_sam2_mask_nodes(prompt_graph, mask_prompt, mask_index)
            mask_source_ref: list[Any] = [QWEN_NODE_SAM2_SEG, 0]
        else:
            if not uploaded_mask_name:
                raise ValueError("Keine Maskendatei für manuelles Inpainting vorhanden.")
            prompt_graph[QWEN_NODE_LOAD_MASK] = {
                "class_type": "LoadImage",
                "inputs": {"image": uploaded_mask_name},
                "_meta": {"title": "Load Binary Mask (White = Inpaint, Black = Keep Original)"},
            }
            prompt_graph[QWEN_NODE_IMAGE_TO_MASK] = {
                "class_type": "ImageToMask",
                "inputs": {
                    "image": [QWEN_NODE_LOAD_MASK, 0],
                    "channel": "red",
                },
                "_meta": {"title": "Image To Mask"},
            }
            mask_source_ref = [QWEN_NODE_IMAGE_TO_MASK, 0]

        final_mask_ref = _configure_mask_grow_blur_preview(
            prompt_graph,
            mask_source_ref,
            mask_blur=mask_blur,
            mask_grow=mask_grow,
        )
        prompt_graph[QWEN_NODE_SCALE_OUT] = {
            "class_type": "ImageScale",
            "inputs": {
                "image": [QWEN_NODE_VAE_DECODE, 0],
                "upscale_method": "lanczos",
                "width": int(orig_width),
                "height": int(orig_height),
                "crop": "disabled",
            },
            "_meta": {"title": "Scale Generated Result Back to Original Resolution"},
        }
        prompt_graph[QWEN_NODE_COMPOSITE] = {
            "class_type": "ImageCompositeMasked",
            "inputs": {
                "destination": [QWEN_NODE_LOAD_IMAGE, 0],
                "source": [QWEN_NODE_SCALE_OUT, 0],
                "x": 0,
                "y": 0,
                "resize_source": True,
                "mask": final_mask_ref,
            },
            "_meta": {"title": "Stitch Inpainted Area onto Untouched Original"},
        }
        prompt_graph[QWEN_NODE_SAVE_IMAGE]["inputs"]["images"] = [QWEN_NODE_COMPOSITE, 0]
        prompt_graph[QWEN_NODE_SAVE_IMAGE]["inputs"]["filename_prefix"] = "qwen21_inpaint"
    else:
        prompt_graph[QWEN_NODE_SAVE_IMAGE]["inputs"]["images"] = [QWEN_NODE_VAE_DECODE, 0]
        prompt_graph[QWEN_NODE_SAVE_IMAGE]["inputs"]["filename_prefix"] = "qwen21_edit"

    return prompt_graph


def make_editor_preview(image: Image.Image) -> Image.Image:
    """Downscaled RGB copy (max QWEN_EDITOR_MAX_SIDE px) for the lightweight mask editor."""
    preview = image.convert("RGB").copy()
    preview.thumbnail(
        (QWEN_EDITOR_MAX_SIDE, QWEN_EDITOR_MAX_SIDE),
        Image.Resampling.LANCZOS,
    )
    return preview


def image_to_data_url(image: Image.Image, quality: int = 92) -> str:
    """Encode a PIL image as a JPEG data URL for client-side canvas preview."""
    buf = BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def load_image_into_mask_editor(image: Image.Image | None, mode: str) -> Any:
    """Push a downscaled preview data URL of <image1> into the mask painter bridge (manual inpainting only)."""
    if mode != QWEN_MODE_INPAINT_MANUAL:
        return gr.update()
    if image is None:
        return ""
    return image_to_data_url(make_editor_preview(image))


def decode_mask_data_url(data: str | None) -> Image.Image | None:
    """Decode a base64 PNG/image data URL from the canvas mask painter into an L-mode image."""
    if not data or not isinstance(data, str):
        return None
    stripped = data.strip()
    if not stripped.startswith("data:image/") or "," not in stripped:
        return None
    _, b64_part = stripped.split(",", 1)
    try:
        raw = base64.b64decode(b64_part, validate=True)
        with Image.open(BytesIO(raw)) as im:
            im.load()
            return im.convert("L")
    except (ValueError, OSError, binascii.Error):
        return None


def build_manual_inpaint_inputs(
    original: Image.Image | None,
    painted_mask_data: str | None,
    override_mask: Image.Image | None = None,
) -> tuple[Image.Image, Image.Image]:
    """Build full-res RGB original image and aligned binary RGB mask (white = inpaint)."""
    if original is None:
        raise ValueError("Bitte zuerst oben unter ② ein Eingabebild hochladen.")
    orig_rgb = original.convert("RGB")
    target = orig_rgb.size

    if override_mask is not None:
        mask_l = override_mask.convert("L")
        if mask_l.size != target:
            mask_l = mask_l.resize(target, Image.Resampling.NEAREST)
        mask_l = mask_l.point(lambda p: 255 if p > 127 else 0)
    else:
        painted = decode_mask_data_url(painted_mask_data)
        if painted is None:
            raise ValueError(
                "Keine Maske erkannt – bitte den gewünschten Bereich im Masken-Editor mit dem Pinsel übermalen "
                "(oder optional eine fertige binäre Maske hochladen)."
            )
        ow, oh = target
        pw, ph = painted.size
        if pw <= 0 or ph <= 0 or abs((ow / oh) - (pw / ph)) > 0.02 * (ow / oh):
            raise ValueError(
                "Die gemalte Maske passt nicht zum aktuellen Eingabebild – bitte „Bild in Masken-Editor laden / "
                "Maske zurücksetzen“ klicken und neu malen."
            )
        mask_l = (
            painted.resize(target, Image.Resampling.NEAREST)
            if painted.size != target
            else painted
        )
        mask_l = mask_l.point(lambda p: 255 if p > 127 else 0)

    if mask_l.getbbox() is None:
        raise ValueError(
            "Keine Maske erkannt – bitte den gewünschten Bereich im Masken-Editor mit dem Pinsel übermalen "
            "(oder optional eine fertige binäre Maske hochladen)."
        )

    return orig_rgb, mask_l.convert("RGB")


def _ensure_florence_sam2_available(object_info: dict[str, Any]) -> None:
    """Verify Florence-2 and SAM2 ComfyUI nodes exist in live /object_info."""
    required = ("DownloadAndLoadFlorence2Model", "Florence2Run", "Florence2toCoordinates", "DownloadAndLoadSAM2Model", "Sam2Segmentation")
    missing = [name for name in required if name not in object_info]
    if missing:
        raise RuntimeError(
            "Inpainting per Prompt benötigt ComfyUI-Florence2 und ComfyUI-segment-anything-2 "
            f"(fehlende Nodes in /object_info: {', '.join(missing)}). "
            "Alternativ 'Manuelles Inpainting (Pinsel / Masken-Upload)' wählen."
        )


def build_h3_i2v_graph(
    object_info: dict[str, Any],
    *,
    model_file: str,
    first_image_name: str,
    last_image_name: str | None = None,
    prompt: str,
    audio_prompt: str = "",
    negative_prompt: str = "",
    width: int,
    height: int,
    length: int,
    steps: int,
    cfg: float,
    sampler: str,
    scheduler: str,
    seed: int,
    enable_audio: bool = True,
    filename_prefix: str = "video/H3_10Eros",
    ref_image_name: str | None = None,
    cond_mode: str = "i2v",
    ref_image_size: str = "max",
    two_pass: bool = False,
    upscale_width: int | None = None,
    upscale_height: int | None = None,
    pass2_steps: int = H3_TURBO_PASS2_STEPS,
    pass2_denoise: float = H3_DEFAULT_PASS2_DENOISE,
    upscale_model: str = H3_DEFAULT_LATENT_UPSCALER,
) -> dict[str, Any]:
    """Build and validate a MiniMax H3 / 10Eros-Max ComfyUI API workflow (1/2-pass, I2V/Ref2VA)."""
    is_ref2va = cond_mode in ("ref2va_anchor", "ref2va_pure")
    required_nodes = [
        n
        for n in H3_REQUIRED_NODES
        if not (is_ref2va and n == "MiniMaxH3ImageToVideo")
    ]
    if is_ref2va:
        required_nodes.append("MiniMaxH3ReferenceToVideo")
        if cond_mode == "ref2va_anchor":
            required_nodes.append("MiniMaxH3AddGuide")
    if enable_audio:
        required_nodes.append("VAEDecodeAudio")
    if two_pass:
        required_nodes.extend(
            ["LatentUpscaleModelLoader", "MiniMaxH3LatentUpscaleWithModel"]
        )
    missing_nodes = [n for n in required_nodes if n not in object_info]
    if missing_nodes:
        raise RuntimeError(
            f"Fehlende ComfyUI-Nodes für MiniMax H3: {', '.join(missing_nodes)}"
        )

    unet_opts = _extract_combo_options(
        _h3_node_inputs(object_info["UNETLoader"]).get("unet_name")
    ) or []
    if model_file not in unet_opts:
        raise RuntimeError(
            f"Modell '{model_file}' fehlt in ComfyUI – Download-Log /workspace/logs/download.log prüfen"
        )

    clip_inputs = _h3_node_inputs(object_info["CLIPLoader"])
    clip_opts = _extract_combo_options(clip_inputs.get("clip_name")) or []
    if not clip_opts:
        raise RuntimeError(
            "H3 Text-Encoder fehlt in ComfyUI – Download-Log /workspace/logs/download.log prüfen"
        )
    h3_clip_opts = [
        o
        for o in clip_opts
        if any(k in str(o).lower() for k in ("qwen3vl_32b", "minimax", "heretic"))
    ]
    if not h3_clip_opts:
        raise RuntimeError(
            f"H3 Text-Encoder '{H3_DEFAULT_TEXT_ENCODER}' fehlt in ComfyUI – "
            "Download-Log /workspace/logs/download.log prüfen"
        )
    clip_name = _h3_pick(
        h3_clip_opts, H3_DEFAULT_TEXT_ENCODER, ("qwen3vl_32b", "heretic")
    )

    clip_type_opts = _extract_combo_options(clip_inputs.get("type")) or []
    if "minimax" not in clip_type_opts:
        raise RuntimeError(
            f"CLIPLoader-Typ 'minimax' fehlt in ComfyUI (verfügbar: {clip_type_opts})."
        )

    vae_opts = _extract_combo_options(
        _h3_node_inputs(object_info["VAELoader"]).get("vae_name")
    ) or []
    video_vae_opts = [
        v for v in vae_opts if "audio" not in str(v).lower() and "video_vae" in str(v).lower()
    ]
    if not video_vae_opts:
        raise RuntimeError(
            "H3 Video-VAE fehlt in ComfyUI – Download-Log /workspace/logs/download.log prüfen"
        )
    video_vae = _h3_pick(video_vae_opts, H3_DEFAULT_VIDEO_VAE, ("video_vae",))

    audio_vae: str | None = None
    if enable_audio:
        audio_vae_opts = [v for v in vae_opts if "audio_vae" in str(v).lower()]
        if not audio_vae_opts:
            raise RuntimeError(
                "H3 Audio-VAE fehlt in ComfyUI – Download-Log /workspace/logs/download.log prüfen"
            )
        audio_vae = _h3_pick(audio_vae_opts, H3_DEFAULT_AUDIO_VAE, ("audio_vae",))

    used_upscaler: str | None = None
    if two_pass:
        upscaler_opts = _extract_combo_options(
            _h3_node_inputs(object_info["LatentUpscaleModelLoader"]).get("model_name")
        ) or []
        if not upscaler_opts:
            raise RuntimeError(
                f"3D-Latent-Upscaler '{H3_DEFAULT_LATENT_UPSCALER}' fehlt unter "
                "/workspace/ComfyUI/models/latent_upscale_models/ – bitte Datei nachladen "
                "oder '2-Pass 3D-Latent-Upscaler' deaktivieren."
            )
        used_upscaler = _h3_pick(
            upscaler_opts, upscale_model, ("minimax_h3", "upscaler")
        )

    sampler_opts = _extract_combo_options(
        _h3_node_inputs(object_info["KSamplerSelect"]).get("sampler_name")
    ) or []
    used_sampler = (
        sampler if sampler in sampler_opts else _h3_pick(sampler_opts, "euler", ("euler",))
    )

    sched_opts = _extract_combo_options(
        _h3_node_inputs(object_info["BasicScheduler"]).get("scheduler")
    ) or []
    used_scheduler = (
        scheduler if scheduler in sched_opts else _h3_pick(sched_opts, "simple", ("simple",))
    )

    full_prompt = (prompt or "").strip()
    if enable_audio:
        audio_clean = (audio_prompt or "").strip()
        if audio_clean:
            sep = "\n\n" if full_prompt else ""
            full_prompt = f"{full_prompt}{sep}Audio: {audio_clean}"
        if not full_prompt:
            full_prompt = "Natural smooth motion with ambient room tone."
    elif not full_prompt:
        full_prompt = "Natural smooth motion."

    prompt_graph: dict[str, Any] = {
        H3_NODE_UNET: {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": model_file, "weight_dtype": "default"},
        },
        H3_NODE_CLIP: {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "minimax", "device": "default"},
        },
        H3_NODE_VIDEO_VAE: {
            "class_type": "VAELoader",
            "inputs": {"vae_name": video_vae},
        },
    }
    if enable_audio and audio_vae is not None:
        prompt_graph[H3_NODE_AUDIO_VAE] = {
            "class_type": "VAELoader",
            "inputs": {"vae_name": audio_vae},
        }

    if "MiniMaxH3SigmaShift" in object_info:
        prompt_graph[H3_NODE_SHIFT] = {
            "class_type": "MiniMaxH3SigmaShift",
            "inputs": {
                "model": [H3_NODE_UNET, 0],
                "shift_video": float(H3_SHIFT_VIDEO),
                "shift_audio": float(H3_SHIFT_AUDIO),
            },
        }
        model_ref: list[Any] = [H3_NODE_SHIFT, 0]
    else:
        model_ref = [H3_NODE_UNET, 0]

    if first_image_name:
        prompt_graph[H3_NODE_FIRST_FRAME] = {
            "class_type": "LoadImage",
            "inputs": {"image": first_image_name},
        }
    if last_image_name:
        prompt_graph[H3_NODE_LAST_FRAME] = {
            "class_type": "LoadImage",
            "inputs": {"image": last_image_name},
        }
    if ref_image_name:
        prompt_graph[H3_NODE_REF_IMAGE] = {
            "class_type": "LoadImage",
            "inputs": {"image": ref_image_name},
        }

    if is_ref2va:
        used_ref_size = ref_image_size if ref_image_size in H3_REF_SIZE_CHOICES else "max"
        ref_inputs: dict[str, Any] = {
            "clip": [H3_NODE_CLIP, 0],
            "vae": [H3_NODE_VIDEO_VAE, 0],
            "prompt": _format_h3_ref2va_prompt(full_prompt, bool(ref_image_name)),
            "width": int(width),
            "height": int(height),
            "length": int(length),
            "ref_image_size": used_ref_size,
        }
        if enable_audio and audio_vae is not None:
            ref_inputs["audio_vae"] = [H3_NODE_AUDIO_VAE, 0]
        ref_idx = 1
        if first_image_name:
            ref_inputs[f"ref_images.ref_image_{ref_idx}"] = [H3_NODE_FIRST_FRAME, 0]
            ref_idx += 1
        if ref_image_name:
            ref_inputs[f"ref_images.ref_image_{ref_idx}"] = [H3_NODE_REF_IMAGE, 0]
        prompt_graph[H3_NODE_I2V] = {
            "class_type": "MiniMaxH3ReferenceToVideo",
            "inputs": ref_inputs,
        }
        pass1_cond_ref: list[Any] = [H3_NODE_I2V, 0]
        pass1_latent_ref: list[Any] = [H3_NODE_I2V, 1]
        if cond_mode == "ref2va_anchor":
            if first_image_name:
                prompt_graph[H3_NODE_ADD_GUIDE_FIRST] = {
                    "class_type": "MiniMaxH3AddGuide",
                    "inputs": {
                        "positive": pass1_cond_ref,
                        "vae": [H3_NODE_VIDEO_VAE, 0],
                        "latent": pass1_latent_ref,
                        "image": [H3_NODE_FIRST_FRAME, 0],
                        "frame_idx": 0,
                    },
                }
                pass1_cond_ref = [H3_NODE_ADD_GUIDE_FIRST, 0]
            if last_image_name:
                prompt_graph[H3_NODE_ADD_GUIDE_LAST] = {
                    "class_type": "MiniMaxH3AddGuide",
                    "inputs": {
                        "positive": pass1_cond_ref,
                        "vae": [H3_NODE_VIDEO_VAE, 0],
                        "latent": pass1_latent_ref,
                        "image": [H3_NODE_LAST_FRAME, 0],
                        "frame_idx": -1,
                    },
                }
                pass1_cond_ref = [H3_NODE_ADD_GUIDE_LAST, 0]
    else:
        h3_inputs: dict[str, Any] = {
            "clip": [H3_NODE_CLIP, 0],
            "vae": [H3_NODE_VIDEO_VAE, 0],
            "prompt": full_prompt,
            "width": int(width),
            "height": int(height),
            "length": int(length),
        }
        if first_image_name:
            h3_inputs["first_frame"] = [H3_NODE_FIRST_FRAME, 0]
        if last_image_name:
            h3_inputs["last_frame"] = [H3_NODE_LAST_FRAME, 0]
        prompt_graph[H3_NODE_I2V] = {
            "class_type": "MiniMaxH3ImageToVideo",
            "inputs": h3_inputs,
        }
        pass1_cond_ref = [H3_NODE_I2V, 0]
        pass1_latent_ref = [H3_NODE_I2V, 1]

    used_cfg = max(1.0, float(cfg))
    use_cfg_guider = used_cfg > 1.0 and "CFGGuider" in object_info and "CLIPTextEncode" in object_info
    if use_cfg_guider:
        prompt_graph[H3_NODE_NEG_PROMPT] = {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "clip": [H3_NODE_CLIP, 0],
                "text": (negative_prompt or "").strip(),
            },
        }
        prompt_graph[H3_NODE_GUIDER] = {
            "class_type": "CFGGuider",
            "inputs": {
                "model": model_ref,
                "positive": pass1_cond_ref,
                "negative": [H3_NODE_NEG_PROMPT, 0],
                "cfg": used_cfg,
            },
        }
    else:
        prompt_graph[H3_NODE_GUIDER] = {
            "class_type": "BasicGuider",
            "inputs": {
                "model": model_ref,
                "conditioning": pass1_cond_ref,
            },
        }

    prompt_graph[H3_NODE_NOISE] = {
        "class_type": "RandomNoise",
        "inputs": {"noise_seed": int(seed)},
    }
    prompt_graph[H3_NODE_SAMPLER_SELECT] = {
        "class_type": "KSamplerSelect",
        "inputs": {"sampler_name": used_sampler},
    }
    prompt_graph[H3_NODE_SCHEDULER] = {
        "class_type": "BasicScheduler",
        "inputs": {
            "model": model_ref,
            "scheduler": used_scheduler,
            "steps": max(1, min(50, int(steps))),
            "denoise": 1.0,
        },
    }
    prompt_graph[H3_NODE_SAMPLER] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": [H3_NODE_NOISE, 0],
            "guider": [H3_NODE_GUIDER, 0],
            "sampler": [H3_NODE_SAMPLER_SELECT, 0],
            "sigmas": [H3_NODE_SCHEDULER, 0],
            "latent_image": pass1_latent_ref,
        },
    }

    video_samples_ref: list[Any] = [H3_NODE_SAMPLER, 0]
    if two_pass and used_upscaler is not None:
        w2 = int(upscale_width or width)
        h2 = int(upscale_height or height)
        prompt_graph[H3_NODE_UPSCALER_LOAD] = {
            "class_type": "LatentUpscaleModelLoader",
            "inputs": {"model_name": used_upscaler},
        }
        prompt_graph[H3_NODE_UPSCALE] = {
            "class_type": "MiniMaxH3LatentUpscaleWithModel",
            "inputs": {
                "model": [H3_NODE_UPSCALER_LOAD, 0],
                "samples": [H3_NODE_SAMPLER, 0],
                "width": w2,
                "height": h2,
            },
        }

        if is_ref2va:
            # Branch from clean H3_NODE_I2V[0] (contains minimax_refs without Pass-1 keyframes)
            pass2_cond_ref: list[Any] = [H3_NODE_I2V, 0]
            if cond_mode == "ref2va_anchor":
                if first_image_name:
                    prompt_graph[H3_NODE_ADD_GUIDE_FIRST_P2] = {
                        "class_type": "MiniMaxH3AddGuide",
                        "inputs": {
                            "positive": pass2_cond_ref,
                            "vae": [H3_NODE_VIDEO_VAE, 0],
                            "latent": [H3_NODE_UPSCALE, 0],
                            "image": [H3_NODE_FIRST_FRAME, 0],
                            "frame_idx": 0,
                        },
                    }
                    pass2_cond_ref = [H3_NODE_ADD_GUIDE_FIRST_P2, 0]
                if last_image_name:
                    prompt_graph[H3_NODE_ADD_GUIDE_LAST_P2] = {
                        "class_type": "MiniMaxH3AddGuide",
                        "inputs": {
                            "positive": pass2_cond_ref,
                            "vae": [H3_NODE_VIDEO_VAE, 0],
                            "latent": [H3_NODE_UPSCALE, 0],
                            "image": [H3_NODE_LAST_FRAME, 0],
                            "frame_idx": -1,
                        },
                    }
                    pass2_cond_ref = [H3_NODE_ADD_GUIDE_LAST_P2, 0]
        else:
            p2_i2v_inputs: dict[str, Any] = {
                "clip": [H3_NODE_CLIP, 0],
                "vae": [H3_NODE_VIDEO_VAE, 0],
                "prompt": full_prompt,
                "width": w2,
                "height": h2,
                "length": int(length),
            }
            if first_image_name:
                p2_i2v_inputs["first_frame"] = [H3_NODE_FIRST_FRAME, 0]
            if last_image_name:
                p2_i2v_inputs["last_frame"] = [H3_NODE_LAST_FRAME, 0]
            prompt_graph[H3_NODE_I2V_P2] = {
                "class_type": "MiniMaxH3ImageToVideo",
                "inputs": p2_i2v_inputs,
            }
            pass2_cond_ref = [H3_NODE_I2V_P2, 0]

        if use_cfg_guider:
            prompt_graph[H3_NODE_GUIDER_P2] = {
                "class_type": "CFGGuider",
                "inputs": {
                    "model": model_ref,
                    "positive": pass2_cond_ref,
                    "negative": [H3_NODE_NEG_PROMPT, 0],
                    "cfg": used_cfg,
                },
            }
        else:
            prompt_graph[H3_NODE_GUIDER_P2] = {
                "class_type": "BasicGuider",
                "inputs": {
                    "model": model_ref,
                    "conditioning": pass2_cond_ref,
                },
            }

        p2_sched = "simple" if "simple" in sched_opts else used_scheduler
        p2_basic_denoise = _h3_sigma_to_basic_denoise(pass2_denoise, H3_SHIFT_VIDEO)
        prompt_graph[H3_NODE_NOISE_P2] = {
            "class_type": "RandomNoise",
            "inputs": {"noise_seed": int(seed) + 1},
        }
        prompt_graph[H3_NODE_SCHEDULER_P2] = {
            "class_type": "BasicScheduler",
            "inputs": {
                "model": model_ref,
                "scheduler": p2_sched,
                "steps": max(1, min(20, int(pass2_steps))),
                "denoise": p2_basic_denoise,
            },
        }
        prompt_graph[H3_NODE_SAMPLER_P2] = {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": [H3_NODE_NOISE_P2, 0],
                "guider": [H3_NODE_GUIDER_P2, 0],
                "sampler": [H3_NODE_SAMPLER_SELECT, 0],
                "sigmas": [H3_NODE_SCHEDULER_P2, 0],
                "latent_image": [H3_NODE_UPSCALE, 0],
            },
        }
        video_samples_ref = [H3_NODE_SAMPLER_P2, 0]

    prompt_graph[H3_NODE_VAE_DECODE] = {
        "class_type": "VAEDecode",
        "inputs": {
            "samples": video_samples_ref,
            "vae": [H3_NODE_VIDEO_VAE, 0],
        },
    }

    cv_schema = _h3_node_inputs(object_info["CreateVideo"])
    cv_inputs: dict[str, Any] = {
        "images": [H3_NODE_VAE_DECODE, 0],
        "fps": float(H3_FPS),
    }
    if enable_audio:
        # Always decode audio from Pass 1 so Pass-2 re-noising never degrades stereo audio.
        prompt_graph[H3_NODE_VAE_DECODE_AUDIO] = {
            "class_type": "VAEDecodeAudio",
            "inputs": {
                "samples": [H3_NODE_SAMPLER, 0],
                "vae": [H3_NODE_AUDIO_VAE, 0],
            },
        }
        cv_inputs["audio"] = [H3_NODE_VAE_DECODE_AUDIO, 0]
    if "bit_depth" in cv_schema:
        bd_opts = _extract_combo_options(cv_schema["bit_depth"]) or []
        if "auto" in bd_opts:
            cv_inputs["bit_depth"] = "auto"
    prompt_graph[H3_NODE_CREATE_VIDEO] = {
        "class_type": "CreateVideo",
        "inputs": cv_inputs,
    }

    sv_schema = _h3_node_inputs(object_info["SaveVideo"])
    sv_inputs: dict[str, Any] = {
        "video": [H3_NODE_CREATE_VIDEO, 0],
        "filename_prefix": filename_prefix,
    }
    fmt_spec = sv_schema.get("format")
    if fmt_spec is not None:
        fmt_opts = _extract_combo_options(fmt_spec) or []
        fmt_choice = (
            "mp4"
            if "mp4" in fmt_opts
            else ("auto" if "auto" in fmt_opts else (fmt_opts[0] if fmt_opts else None))
        )
        if fmt_choice is not None:
            sv_inputs["format"] = fmt_choice
            if isinstance(fmt_spec, (list, tuple)) and fmt_spec[0] in ("DYNAMIC_COMBO", "COMFY_DYNAMICCOMBO_V3"):
                fmt_sub = _h3_dynamic_combo_subinputs(fmt_spec, str(fmt_choice))
                if "codec" in fmt_sub:
                    codec_opts = _extract_combo_options(fmt_sub["codec"]) or []
                    codec_choice = (
                        "h264"
                        if "h264" in codec_opts
                        else ("auto" if "auto" in codec_opts else (codec_opts[0] if codec_opts else None))
                    )
                    if codec_choice is not None:
                        sv_inputs["format.codec"] = codec_choice
            elif "codec" in sv_schema:
                codec_opts = _extract_combo_options(sv_schema["codec"]) or []
                if "h264" in codec_opts:
                    sv_inputs["codec"] = "h264"
                elif "auto" in codec_opts:
                    sv_inputs["codec"] = "auto"
    elif "codec" in sv_schema:
        codec_opts = _extract_combo_options(sv_schema["codec"]) or []
        if "h264" in codec_opts:
            sv_inputs["codec"] = "h264"
        elif "auto" in codec_opts:
            sv_inputs["codec"] = "auto"

    prompt_graph[H3_NODE_SAVE_VIDEO] = {
        "class_type": "SaveVideo",
        "inputs": sv_inputs,
    }

    validation_errors = _assert_inputs_known(
        prompt_graph, object_info
    ) + validate_workflow_against_object_info(prompt_graph, object_info)
    if validation_errors:
        raise ValueError(
            "MiniMax-H3-Workflow-Validierung gegen /object_info fehlgeschlagen:\n- "
            + "\n- ".join(validation_errors)
        )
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


def _is_interrupted_status(status: dict[str, Any]) -> bool:
    """Return True if a ComfyUI history status block represents an /interrupt cancellation."""
    messages = status.get("messages") or []
    for item in messages:
        if isinstance(item, (list, tuple)) and item and item[0] == "execution_interrupted":
            return True
    return "execution_interrupted" in str(status).lower()


def _check_prompt_history(
    prompt_id: str, comfyui_url: str = COMFYUI_URL
) -> dict[str, Any] | None:
    """Query ComfyUI /history/{prompt_id} once; return entry when finished or raise on error/interrupt."""
    resp = requests.get(f"{comfyui_url}/history/{prompt_id}", timeout=15)
    resp.raise_for_status()
    history = resp.json()
    if prompt_id not in history:
        return None
    entry = history[prompt_id]
    status = entry.get("status", {})
    if _is_interrupted_status(status):
        raise JobInterruptedError(f"ComfyUI-Job {prompt_id} wurde unterbrochen.")
    if status.get("status_str") == "error":
        raise RuntimeError(
            "ComfyUI-Ausführungsfehler:\n"
            + json.dumps(status.get("messages", []), indent=2, ensure_ascii=False)
        )
    if status.get("completed") or entry.get("outputs"):
        return entry
    return None


def _is_prompt_in_comfyui_queue(
    prompt_id: str, comfyui_url: str = COMFYUI_URL
) -> bool | None:
    """Return True if prompt_id is still in ComfyUI running/pending queue, False if gone, None on error."""
    try:
        resp = requests.get(f"{comfyui_url}/queue", timeout=5)
        resp.raise_for_status()
        data = resp.json()
    except (requests.RequestException, ValueError):
        return None
    for key in ("queue_running", "queue_pending"):
        for item in data.get(key) or []:
            if isinstance(item, (list, tuple)) and len(item) >= 2 and str(item[1]) == str(prompt_id):
                return True
    return False


def wait_for_result(
    prompt_id: str,
    comfyui_url: str = COMFYUI_URL,
    timeout_s: float = GENERATION_TIMEOUT_S,
) -> dict[str, Any]:
    """Poll ComfyUI /history/{prompt_id} until finished, errored, or timed out."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        entry = _check_prompt_history(prompt_id, comfyui_url)
        if entry is not None:
            return entry
        time.sleep(1.5)
    raise TimeoutError(
        f"Zeitüberschreitung nach {int(timeout_s)}s beim Warten auf Prompt {prompt_id}."
    )


def _format_duration_mmss(seconds: float) -> str:
    """Format seconds cleanly as M:SS or H:MM:SS."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{mins:02d}:{secs:02d}"
    return f"{mins}:{secs:02d}"


def render_progress_html(
    title: str,
    detail: str = "",
    percent: float | None = None,
    elapsed_s: float | None = None,
    eta_s: float | None = None,
    state: str = "idle",
) -> str:
    """Render a clean themed progress bar card for Gradio gr.HTML."""
    palette = {
        "idle": ("#64748b", "rgba(100,116,139,0.12)", "rgba(100,116,139,0.35)"),
        "running": ("#3b82f6", "rgba(59,130,246,0.10)", "rgba(59,130,246,0.45)"),
        "done": ("#22c55e", "rgba(34,197,94,0.10)", "rgba(34,197,94,0.45)"),
        "cancelled": ("#f59e0b", "rgba(245,158,11,0.10)", "rgba(245,158,11,0.45)"),
        "error": ("#ef4444", "rgba(239,68,68,0.10)", "rgba(239,68,68,0.45)"),
    }
    accent, bg_tint, border_col = palette.get(state, palette["idle"])

    pct_clamped = 0.0 if percent is None else max(0.0, min(100.0, float(percent)))
    pct_label = f"{pct_clamped:.0f}%"

    meta_parts: list[str] = []
    if elapsed_s is not None:
        meta_parts.append(f"Vergangen: {_format_duration_mmss(elapsed_s)}")
    if state == "running":
        if eta_s is not None:
            meta_parts.append(f"Restzeit: ~{_format_duration_mmss(eta_s)}")
        else:
            meta_parts.append("Restzeit wird nach Step 1 berechnet...")
    elif state == "done" and elapsed_s is not None:
        meta_parts.append(f"Fertig in {_format_duration_mmss(elapsed_s)}")
    elif state == "idle":
        meta_parts.append("Bereit – noch kein Job aktiv")

    meta_text = " · ".join(meta_parts)
    title_esc = html.escape(title)
    detail_esc = html.escape(detail)
    meta_esc = html.escape(meta_text)

    detail_html = (
        f'<div style="font-size:12px;opacity:0.85;margin-top:4px;word-break:break-word;">{detail_esc}</div>'
        if detail_esc
        else ""
    )

    return (
        f'<div data-state="{html.escape(state)}" style="border:1px solid {border_col};background:{bg_tint};border-radius:10px;'
        f'padding:10px 14px;margin:4px 0 8px 0;font-family:system-ui,-apple-system,sans-serif;">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:6px;">'
        f'<span style="font-weight:600;font-size:13px;">{title_esc}</span>'
        f'<span style="font-weight:700;font-size:13px;color:{accent};font-variant-numeric:tabular-nums;">{pct_label}</span>'
        f"</div>"
        f'<div style="width:100%;height:10px;background:rgba(148,163,184,0.22);border-radius:999px;overflow:hidden;">'
        f'<div style="width:{pct_clamped:.1f}%;height:100%;background:{accent};border-radius:999px;'
        f'transition:width 0.3s ease;"></div>'
        f"</div>"
        f"{detail_html}"
        f'<div style="font-size:12px;opacity:0.78;margin-top:5px;font-variant-numeric:tabular-nums;">{meta_esc}</div>'
        f"</div>"
    )


class _SimpleComfyWS:
    """Minimal stdlib RFC 6455 WebSocket client for ComfyUI /ws progress events."""

    def __init__(
        self, comfyui_url: str, client_id: str, connect_timeout_s: float = 3.0
    ) -> None:
        parsed = urllib.parse.urlparse(comfyui_url)
        use_tls = parsed.scheme == "https"
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if use_tls else 80)
        base_path = parsed.path.rstrip("/")
        ws_path = f"{base_path}/ws?clientId={urllib.parse.quote(client_id)}"

        raw_sock = socket.create_connection((host, port), timeout=connect_timeout_s)
        if use_tls:
            ctx = ssl.create_default_context()
            self._sock: socket.socket = ctx.wrap_socket(raw_sock, server_hostname=host)
        else:
            self._sock = raw_sock

        self._buf = bytearray()
        self.closed = False

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        host_header = f"{host}:{port}" if parsed.port else host
        req = (
            f"GET {ws_path} HTTP/1.1\r\n"
            f"Host: {host_header}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self._sock.sendall(req.encode("ascii"))

        deadline = time.monotonic() + connect_timeout_s
        while b"\r\n\r\n" not in self._buf:
            if time.monotonic() > deadline:
                raise TimeoutError("WebSocket handshake timeout")
            chunk = self._sock.recv(4096)
            if not chunk:
                raise ConnectionError("WebSocket handshake closed by server")
            self._buf.extend(chunk)

        sep_idx = self._buf.index(b"\r\n\r\n") + 4
        header_bytes = bytes(self._buf[:sep_idx])
        del self._buf[:sep_idx]
        status_line = header_bytes.split(b"\r\n", 1)[0]
        if b" 101 " not in status_line:
            raise ConnectionError(f"WebSocket handshake failed: {status_line!r}")

    def close(self) -> None:
        self.closed = True
        try:
            self._sock.close()
        except OSError:
            pass

    def _recv_exact(self, n: int, allow_initial_timeout: bool = False) -> bytes | None:
        while len(self._buf) < n:
            try:
                chunk = self._sock.recv(max(4096, n - len(self._buf)))
            except (TimeoutError, socket.timeout):
                if allow_initial_timeout and not self._buf:
                    return None
                raise
            if not chunk:
                self.closed = True
                return None
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _send_frame(self, opcode: int, payload: bytes = b"") -> None:
        mask_key = os.urandom(4)
        length = len(payload)
        header = bytearray([0x80 | opcode])
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask_key)
        masked = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
        self._sock.sendall(bytes(header) + masked)

    def recv_json(self, timeout_s: float = 0.25) -> dict[str, Any] | None:
        """Read next JSON text message within timeout_s; return None on timeout or non-text frames."""
        if self.closed:
            return None

        fragments: list[bytes] = []
        collecting_text = False

        while not self.closed:
            self._sock.settimeout(timeout_s if not fragments else 3.0)
            head = self._recv_exact(2, allow_initial_timeout=(not fragments))
            if head is None:
                return None

            self._sock.settimeout(3.0)
            b1, b2 = head[0], head[1]
            fin = bool(b1 & 0x80)
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F

            if length == 126:
                ext = self._recv_exact(2)
                if ext is None:
                    return None
                length = struct.unpack("!H", ext)[0]
            elif length == 127:
                ext = self._recv_exact(8)
                if ext is None:
                    return None
                length = struct.unpack("!Q", ext)[0]

            mask_key = b""
            if masked:
                mk = self._recv_exact(4)
                if mk is None:
                    return None
                mask_key = mk

            payload = self._recv_exact(length) if length > 0 else b""
            if payload is None:
                return None
            if masked and payload:
                payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))

            if opcode == 0x8:  # close
                self.close()
                return None
            if opcode == 0x9:  # ping
                try:
                    self._send_frame(0xA, payload)
                except OSError:
                    self.close()
                if not fragments:
                    return None
                continue
            if opcode == 0xA:  # pong
                if not fragments:
                    return None
                continue
            if opcode == 0x2:  # binary (e.g. preview image)
                if not fragments:
                    return None
                continue
            if opcode == 0x1:  # text
                collecting_text = True
                fragments = [payload]
            elif opcode == 0x0 and collecting_text:
                fragments.append(payload)
            else:
                continue

            if fin and collecting_text:
                try:
                    data = json.loads(b"".join(fragments).decode("utf-8"))
                    return data if isinstance(data, dict) else None
                except (UnicodeDecodeError, json.JSONDecodeError):
                    return None
        return None


def iter_comfyui_job(
    prompt_graph: dict[str, Any],
    client_id: str,
    node_labels: dict[str, str],
    step_node_offsets: dict[str, tuple[int, int]],
    total_steps_hint: int = 0,
    post_sampling_nodes: tuple[str, ...] = (),
    decode_buffer_s: float = 2.0,
    comfyui_url: str = COMFYUI_URL,
    timeout_s: float = GENERATION_TIMEOUT_S,
    cancel_event: threading.Event | None = None,
) -> Iterator[tuple[str, Any]]:
    """Submit a ComfyUI job and stream ('submitted', id), ('progress', info), ('done', history), or ('cancelled', info)."""
    ws: _SimpleComfyWS | None = None
    try:
        ws = _SimpleComfyWS(comfyui_url, client_id, connect_timeout_s=3.0)
    except Exception:  # noqa: BLE001
        ws = None

    try:
        prompt_id = submit_prompt(prompt_graph, client_id, comfyui_url)
        yield ("submitted", prompt_id)

        job_started = time.monotonic()
        deadline = job_started + timeout_s
        last_history_check = 0.0
        last_progress_emit = 0.0
        cancel_detected_at: float | None = None
        last_queue_check = 0.0

        current_node: str | None = None
        current_phase = "Vorbereitung & Modell-Laden"
        step = 0
        max_steps = max(0, int(total_steps_hint))
        sampling_started_at: float | None = None
        post_started_at: float | None = None

        def _make_progress_payload() -> dict[str, Any]:
            now = time.monotonic()
            job_elapsed = now - job_started
            if post_started_at is not None or (
                current_node is not None and current_node in post_sampling_nodes
            ):
                p_start = post_started_at or now
                frac = 0.95
                eta: float | None = max(1.0, decode_buffer_s - (now - p_start))
            elif max_steps > 0 and sampling_started_at is not None:
                clamped = min(max_steps, max(0, step))
                frac = 0.05 + 0.87 * (clamped / max_steps)
                if clamped >= 1:
                    s_elapsed = max(0.05, now - sampling_started_at)
                    eta = max(1.0, (max_steps - clamped) * (s_elapsed / clamped) + decode_buffer_s)
                else:
                    eta = None
            else:
                frac = 0.05
                eta = None
            return {
                "prompt_id": prompt_id,
                "phase": current_phase,
                "node": current_node,
                "step": step,
                "max_steps": max_steps,
                "fraction": frac,
                "elapsed_s": job_elapsed,
                "eta_s": eta,
            }

        yield ("progress", _make_progress_payload())
        last_progress_emit = time.monotonic()

        while time.monotonic() < deadline:
            force_history_check = False
            got_ws_update = False

            if ws is not None and not ws.closed:
                burst_end = time.monotonic() + 0.75
                while time.monotonic() < burst_end:
                    if cancel_event is not None and cancel_event.is_set() and cancel_detected_at is None:
                        cancel_detected_at = time.monotonic()
                        current_phase = "Sofort-Abbruch läuft (stoppe aktuellen Step in ComfyUI)..."
                        yield ("progress", _make_progress_payload())
                    try:
                        msg = ws.recv_json(timeout_s=0.2)
                    except (OSError, TimeoutError, struct.error, ValueError):
                        ws.close()
                        break
                    if msg is None:
                        break
                    msg_type = msg.get("type")
                    data = msg.get("data")
                    if not isinstance(data, dict):
                        continue
                    msg_pid = data.get("prompt_id")
                    if msg_pid and msg_pid != prompt_id:
                        continue

                    if msg_type == "executing":
                        node = data.get("node")
                        if node is None:
                            force_history_check = True
                            break
                        current_node = str(node)
                        current_phase = node_labels.get(
                            current_node, f"Verarbeite Node {current_node}"
                        )
                        if (
                            current_node in post_sampling_nodes
                            and post_started_at is None
                        ):
                            post_started_at = time.monotonic()
                        elif (
                            current_node in step_node_offsets
                            and sampling_started_at is None
                        ):
                            sampling_started_at = time.monotonic()
                        got_ws_update = True
                    elif msg_type == "progress":
                        val = int(data.get("value", 0) or 0)
                        max_val = int(data.get("max", 0) or 0)
                        node_key = str(data.get("node") or current_node or "")
                        if node_key in step_node_offsets:
                            offset, local_budget = step_node_offsets[node_key]
                            if max_val > 0 and max_val <= local_budget:
                                step = offset + val
                                max_steps = total_steps_hint or (offset + max_val)
                            else:
                                step = val
                                max_steps = max_val or total_steps_hint or 0
                        else:
                            step = val
                            max_steps = max_val or total_steps_hint or 0
                        if sampling_started_at is None:
                            sampling_started_at = time.monotonic()
                        got_ws_update = True
                    elif msg_type == "execution_interrupted":
                        yield ("cancelled", _make_progress_payload())
                        return
                    elif msg_type == "execution_error":
                        node_id = data.get("node_id", "?")
                        node_type = data.get("node_type", "?")
                        exc_msg = data.get("exception_message", "Unbekannter Fehler")
                        raise RuntimeError(
                            f"ComfyUI-Fehler in Node {node_id} ({node_type}): {exc_msg}"
                        )
            else:
                time.sleep(0.8)

            now = time.monotonic()
            if cancel_event is not None and cancel_event.is_set():
                if cancel_detected_at is None:
                    cancel_detected_at = now
                    current_phase = "Sofort-Abbruch läuft (stoppe aktuellen Step in ComfyUI)..."
                    last_progress_emit = now
                    yield ("progress", _make_progress_payload())
                if now - cancel_detected_at >= 1.0 and now - last_queue_check >= 1.0:
                    last_queue_check = now
                    in_queue = _is_prompt_in_comfyui_queue(prompt_id, comfyui_url)
                    if in_queue is False or (now - cancel_detected_at >= 6.0):
                        yield ("cancelled", _make_progress_payload())
                        return

            if force_history_check or (now - last_history_check >= 1.2):
                last_history_check = now
                try:
                    entry = _check_prompt_history(prompt_id, comfyui_url)
                except JobInterruptedError:
                    yield ("cancelled", _make_progress_payload())
                    return
                if entry is not None:
                    yield ("done", entry)
                    return

            if got_ws_update or (now - last_progress_emit >= 0.9):
                last_progress_emit = now
                yield ("progress", _make_progress_payload())

        raise TimeoutError(
            f"Zeitüberschreitung nach {int(timeout_s)}s beim Warten auf Prompt {prompt_id}."
        )
    finally:
        if ws is not None:
            ws.close()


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
    return Image.open(BytesIO(resp.content)).convert("RGB")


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
    out_path = GRADIO_TEMP_DIR / f"video_{uuid.uuid4().hex[:10]}{ext}"
    out_path.write_bytes(resp.content)
    return str(out_path)


_QWEN_NODE_LABELS: dict[str, str] = {
    QWEN_NODE_LOAD_IMAGE: "Eingabebild laden",
    QWEN_NODE_LOAD_REF_IMAGE: "Referenzbild laden",
    QWEN_NODE_UNET_LOADER: "Qwen Diffusion-Modell laden",
    QWEN_NODE_CLIP_LOADER: "Qwen3-VL Text-Encoder laden",
    QWEN_NODE_VAE_LOADER: "Qwen VAE laden",
    QWEN_NODE_LORA_LOADER: "LoRA anwenden",
    QWEN_NODE_CACHE: "KV-Cache initialisieren",
    QWEN_NODE_CFG_NORM: "CFGNorm vorbereiten",
    QWEN_NODE_SCALE_WORK: "Arbeitsauflösung skalieren",
    QWEN_NODE_VAE_ENCODE: "Eingabebild-Latent enkodieren (Img2Img)",
    QWEN_NODE_SCALE_REF: "Referenzbild skalieren",
    QWEN_NODE_TEXT_ENCODE: "Prompt & Bild enkodieren",
    QWEN_NODE_KSAMPLER: "Sampling (Qwen-Image-2.1)",
    QWEN_NODE_VAE_DECODE: "VAE-Decode",
    QWEN_NODE_SAVE_IMAGE: "Bild speichern",
    QWEN_NODE_LOAD_MASK: "Maske laden",
    QWEN_NODE_IMAGE_TO_MASK: "Maske konvertieren",
    QWEN_NODE_GROW_MASK: "Maske erweitern (Grow)",
    QWEN_NODE_MASK_TO_IMAGE: "Maske vorbereiten",
    QWEN_NODE_MASK_BLUR: "Maske weichzeichnen (Blur)",
    QWEN_NODE_BLUR_TO_MASK: "Weiche Maske anwenden",
    QWEN_NODE_SCALE_OUT: "Zurückskalieren",
    QWEN_NODE_COMPOSITE: "Stitch-Back aufs Original",
    QWEN_NODE_FLORENCE_LOADER: "Auto-Maske: Florence-2 laden",
    QWEN_NODE_FLORENCE_RUN: "Auto-Maske: Florence-2 Erkennung",
    QWEN_NODE_FLORENCE_COORDS: "Auto-Maske: Koordinaten",
    QWEN_NODE_SAM2_LOADER: "Auto-Maske: SAM2 laden",
    QWEN_NODE_SAM2_SEG: "Auto-Maske: SAM2 Segmentierung",
    QWEN_NODE_MASK_PREVIEW: "Masken-Vorschau erstellen",
}


def _build_batch_progress_html(
    model_title: str,
    run_idx: int,
    total_runs: int,
    info: dict[str, Any],
    batch_started: float,
    completed_durations: list[float],
    progress: Any,
) -> str:
    """Compute overall batch progress fraction + ETA, update gr.Progress, and render HTML bar."""
    job_frac = float(info.get("fraction", 0.05))
    overall_frac = max(0.0, min(0.99, (run_idx + job_frac) / max(1, total_runs)))
    step = int(info.get("step", 0))
    max_steps = int(info.get("max_steps", 0))
    phase = str(info.get("phase", "Läuft..."))
    step_suffix = f" (Step {step}/{max_steps})" if max_steps > 0 and step > 0 else ""
    img_prefix = f"Bild {run_idx + 1}/{total_runs} · " if total_runs > 1 else ""
    detail = f"{img_prefix}{phase}{step_suffix}"

    job_eta = info.get("eta_s")
    batch_elapsed = time.monotonic() - batch_started
    if job_eta is not None:
        if total_runs > 1:
            avg_per_img = (
                sum(completed_durations) / len(completed_durations)
                if completed_durations
                else (float(info.get("elapsed_s", 0.0)) + float(job_eta))
            )
            eta_s: float | None = float(job_eta) + max(0, total_runs - run_idx - 1) * avg_per_img
        else:
            eta_s = float(job_eta)
    else:
        eta_s = None

    if progress is not None:
        progress(overall_frac, desc=detail)
    return render_progress_html(
        model_title,
        detail=detail,
        percent=overall_frac * 100.0,
        elapsed_s=batch_elapsed,
        eta_s=eta_s,
        state="running",
    )


def _resolve_qwen_bulk_files(bulk_files: Any) -> list[tuple[str, Path]]:
    """Normalize Gradio gr.File(file_count='multiple') values into existing (name, Path) pairs."""
    if not bulk_files:
        return []
    raw_items = bulk_files if isinstance(bulk_files, (list, tuple)) else [bulk_files]
    resolved: list[tuple[str, Path]] = []
    for item in raw_items:
        raw_path = getattr(item, "name", None) if not isinstance(item, (str, Path)) else item
        if not raw_path:
            continue
        path = Path(str(raw_path))
        if path.is_file():
            resolved.append((path.name, path))
    return resolved


def _write_bulk_zip(
    entries: list[tuple[str, Image.Image]], zip_path: Path
) -> str:
    """Write generated PNG images into a ZIP archive under GRADIO_TEMP_DIR and return its path."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = zip_path.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for filename, img in entries:
            buf = BytesIO()
            img.save(buf, format="PNG")
            zf.writestr(filename, buf.getvalue())
    tmp_path.replace(zip_path)
    return str(zip_path)


def run_qwen_edit(
    unet_name: str,
    realism_boost: bool,
    inpaint_mode: str,
    primary_image: Image.Image | None,
    bulk_files: Any,
    painted_mask_data: str | None,
    mask_override: Image.Image | None,
    mask_prompt: str,
    mask_index: str,
    mask_blur: int | float,
    mask_grow: int | float,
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
    denoise: float,
    seed_input: int | float,
    num_generations: int | float,
    resolution: int | float,
    cache_dtype: str,
    session_id: str | None,
    progress: gr.Progress = gr.Progress(),
) -> Iterator[
    tuple[
        Image.Image | None,
        list[tuple[Image.Image, str]],
        Image.Image | None,
        Image.Image | None,
        Any,
        str,
        str,
    ]
]:
    """Run 1..N sequential VRAM-safe Qwen-Image-2.1 jobs (Standard Edit/T2I, Prompt-Inpaint, or Manual-Inpaint)."""
    started = time.monotonic()
    cancel_event = _get_cancel_event(session_id)
    cancel_event.clear()

    gallery_items: list[tuple[Image.Image, str]] = []
    zip_entries: list[tuple[str, Image.Image]] = []
    latest_image: Image.Image | None = None
    latest_mask_preview: Image.Image | None = None
    progress_title = "Qwen-Image-2.1 (Bild-Edit / T2I)"
    run_tag = uuid.uuid4().hex[:10]
    used_mode = inpaint_mode or QWEN_MODE_STANDARD
    is_prompt_inpaint = used_mode == QWEN_MODE_INPAINT_PROMPT
    is_manual_inpaint = used_mode == QWEN_MODE_INPAINT_MANUAL
    is_inpaint = is_prompt_inpaint or is_manual_inpaint

    try:
        prompt_clean = (prompt_text or "").strip()
        if not prompt_clean:
            raise ValueError("Bitte einen Änderungs-Prompt eingeben.")

        final_prompt = compose_qwen_prompt(prompt_clean, bool(realism_boost))
        used_unet = unet_name or QWEN_UNET_BF16
        variants_per_image = max(1, min(MAX_GENERATIONS, int(num_generations or 1)))
        raw_seed = int(seed_input) if seed_input is not None else -1
        used_steps = max(1, int(steps))
        used_cfg = max(1.0, float(cfg))
        used_sampler = sampler_name or QWEN_DEFAULT_SAMPLER
        used_scheduler = scheduler or QWEN_DEFAULT_SCHEDULER
        used_cfg_norm = max(0.0, float(cfg_norm_strength))
        req_denoise = max(0.05, min(1.0, float(denoise)))
        used_resolution = max(0, int(resolution or 0))
        used_blur = max(0, min(32, int(mask_blur)))
        used_grow = max(0, min(24, int(mask_grow)))
        mask_prompt_clean = (mask_prompt or "").strip()
        mask_index_clean = (mask_index or "").strip()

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

        mask_rgb: Image.Image | None = None
        mask_desc = ""
        if is_manual_inpaint:
            orig_rgb, mask_rgb = build_manual_inpaint_inputs(
                primary_image, painted_mask_data, mask_override
            )
            is_bulk = False
            input_items: list[tuple[str, Image.Image | Path | None]] = [("input.png", orig_rgb)]
            mask_desc = f"Manuell | Grow {used_grow}px | Blur {used_blur}px"
        else:
            resolved_bulk = _resolve_qwen_bulk_files(bulk_files)
            is_bulk = len(resolved_bulk) > 0
            if is_prompt_inpaint:
                if not mask_prompt_clean:
                    raise ValueError(
                        "Bitte einen Masken-Prompt eingeben (z. B. 'clothing' oder 'dress')."
                    )
                if not is_bulk and primary_image is None:
                    raise ValueError(
                        "Inpainting per Prompt benötigt ein Eingabebild (Einzelbild oder Bulk)."
                    )
                mask_desc = (
                    f"Auto '{mask_prompt_clean}'"
                    + (f" [idx={mask_index_clean}]" if mask_index_clean else "")
                    + f" | Grow {used_grow}px | Blur {used_blur}px"
                )
            input_items = (
                [(name, path) for name, path in resolved_bulk]
                if is_bulk
                else [("input.png", primary_image)]
            )

        total_images = len(input_items)
        total_runs = total_images * variants_per_image

        progress(0.02, desc="Bereite Backend & Bilder vor...")
        yield (
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(value=None, visible=False),
            render_progress_html(
                progress_title,
                detail=(
                    f"Bereite Bulk-Verarbeitung ({total_images} Bilder × {variants_per_image} Varianten) vor..."
                    if is_bulk
                    else (
                        f"Bereite Inpainting ({mask_desc}) vor..."
                        if is_inpaint
                        else "Bereite ComfyUI-Backend & Eingabebilder vor..."
                    )
                ),
                percent=2.0,
                elapsed_s=time.monotonic() - started,
                state="running",
            ),
            (
                f"Initialisiere Qwen-Image-2.1 Bulk ({total_images} Bilder, gesamt {total_runs} Läufe)..."
                if is_bulk
                else (
                    f"Initialisiere Qwen-Image-2.1 Inpainting ({mask_desc})..."
                    if is_inpaint
                    else "Initialisiere Qwen-Image-2.1..."
                )
            ),
        )

        _ensure_backend_vram_ready(f"{MODEL_QWEN}:{used_unet}")
        template = load_qwen_workflow_template()

        uploaded_ref_name: str | None = None
        ref_w: int | None = None
        ref_h: int | None = None
        if ref_image is not None:
            ref_rgb = ref_image.convert("RGB")
            ref_w, ref_h = ref_rgb.size
            uploaded_ref_name = upload_pil_image_to_comfyui(
                ref_rgb, f"qwen_ref_{run_tag}.png"
            )

        uploaded_mask_name: str | None = None
        if mask_rgb is not None:
            uploaded_mask_name = upload_pil_image_to_comfyui(
                mask_rgb, f"qwen_mask_{run_tag}.png"
            )

        used_seeds: list[int] = []
        completed_durations: list[float] = []
        last_prompt_id = ""
        client_id = str(uuid.uuid4())
        run_idx = -1

        for img_idx, (img_label, img_source) in enumerate(input_items):
            uploaded_image_name: str | None = None
            orig_w: int | None = None
            orig_h: int | None = None
            if isinstance(img_source, Path):
                with Image.open(img_source) as raw_img:
                    rgb_img = raw_img.convert("RGB")
                orig_w, orig_h = rgb_img.size
                uploaded_image_name = upload_pil_image_to_comfyui(
                    rgb_img, f"qwen_bulk_{run_tag}_{img_idx + 1}.png"
                )
                rgb_img.close()
            elif img_source is not None:
                rgb_img = img_source.convert("RGB")
                orig_w, orig_h = rgb_img.size
                uploaded_image_name = upload_pil_image_to_comfyui(
                    rgb_img, f"qwen_input_{run_tag}.png"
                )

            object_info = fetch_object_info()
            if is_prompt_inpaint:
                _ensure_florence_sam2_available(object_info)

            if uploaded_image_name and req_denoise < 0.99:
                denoise_label = f"{req_denoise:.2f} (Img2Img)"
            elif uploaded_image_name:
                denoise_label = "1.00 (nativ)"
            else:
                denoise_label = "1.00 (T2I)"

            if is_prompt_inpaint:
                mode_tag = "Bulk-Prompt-Inpaint" if is_bulk else "Prompt-Inpaint"
            elif is_manual_inpaint:
                mode_tag = "Manuelles Inpaint"
            elif is_bulk:
                mode_tag = "Bulk-Edit"
            elif uploaded_image_name and uploaded_ref_name:
                mode_tag = "Multi-Ref-Edit"
            elif uploaded_image_name:
                mode_tag = "Bild-Edit"
            else:
                mode_tag = "Text-to-Image"

            post_nodes: tuple[str, ...] = (
                (
                    QWEN_NODE_VAE_DECODE,
                    QWEN_NODE_SCALE_OUT,
                    QWEN_NODE_COMPOSITE,
                    QWEN_NODE_SAVE_IMAGE,
                )
                if is_inpaint
                else (QWEN_NODE_VAE_DECODE, QWEN_NODE_SAVE_IMAGE)
            )
            decode_buf = 2.5 if is_inpaint else 2.0

            for var_idx in range(variants_per_image):
                run_idx += 1

                def _emit_qwen_cancelled(done_count: int, detail_txt: str, status_prefix: str) -> tuple[Any, ...]:
                    zip_upd: Any = gr.update(value=None, visible=False)
                    if len(zip_entries) > 1:
                        zip_file = _write_bulk_zip(
                            zip_entries, GRADIO_TEMP_DIR / f"qwen_bulk_{run_tag}.zip"
                        )
                        zip_upd = gr.update(value=zip_file, visible=True)
                    el = time.monotonic() - started
                    s_str = ", ".join(str(s) for s in used_seeds) or "-"
                    mask_part = f" | Maske: {mask_desc}" if is_inpaint else ""
                    s_msg = (
                        f"{status_prefix} | Qwen-Image-2.1 ({mode_tag}, {used_unet}{mask_part}) | "
                        f"Denoise: {denoise_label} | Seeds: {s_str} | Steps: {used_steps} ({used_sampler}/{used_scheduler}) | "
                        f"CFG: {used_cfg:.1f} ({cfg_norm_label}) | LoRAs: {lora_label} | Dauer: {el:.1f}s"
                    )
                    html_bar = render_progress_html(
                        progress_title,
                        detail=detail_txt,
                        percent=(done_count / max(1, total_runs)) * 100.0,
                        elapsed_s=el,
                        state="cancelled",
                    )
                    return (
                        latest_image,
                        gallery_items,
                        latest_image,
                        latest_mask_preview if is_inpaint else gr.update(),
                        zip_upd,
                        html_bar,
                        s_msg,
                    )

                if cancel_event.is_set():
                    yield _emit_qwen_cancelled(
                        len(gallery_items),
                        f"Sofort abgebrochen ({len(gallery_items)}/{total_runs} fertig)",
                        f"SOFORT ABGEBROCHEN ({len(gallery_items)}/{total_runs} Bildern fertig)",
                    )
                    return

                job_started = time.monotonic()
                run_seed = (
                    random.randint(0, 2**53 - 1) if raw_seed < 0 else raw_seed + run_idx
                )
                used_seeds.append(run_seed)

                step_scope = (
                    f"Bulk-Bild {img_idx + 1}/{total_images} ({img_label}) · "
                    f"Variante {var_idx + 1}/{variants_per_image} | Gesamt {run_idx + 1}/{total_runs}"
                    if is_bulk
                    else f"Bild {run_idx + 1}/{total_runs}"
                )
                mask_info = f" | Maske: {mask_desc}" if is_inpaint else ""
                running_status = (
                    f"Läuft (Qwen-Image-2.1 | {mode_tag} | {used_unet}{mask_info}): {step_scope} | "
                    f"Denoise: {denoise_label} | Seed: {run_seed} | Steps: {used_steps} ({used_sampler}/{used_scheduler}) | "
                    f"CFG: {used_cfg:.1f} ({cfg_norm_label}) | LoRAs: {lora_label}"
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
                    denoise=req_denoise,
                    resolution=used_resolution,
                    cache_dtype=cache_dtype,
                    orig_width=orig_w,
                    orig_height=orig_h,
                    ref_width=ref_w,
                    ref_height=ref_h,
                    inpaint_mode=used_mode,
                    uploaded_mask_name=uploaded_mask_name,
                    mask_prompt=mask_prompt_clean,
                    mask_index=mask_index_clean,
                    mask_blur=used_blur,
                    mask_grow=used_grow,
                )

                validation_errors = validate_workflow_against_object_info(
                    prompt_graph, object_info
                )
                if validation_errors:
                    raise ValueError(
                        "Qwen-Workflow-Validierung gegen /object_info fehlgeschlagen:\n- "
                        + "\n- ".join(validation_errors)
                    )

                history_entry: dict[str, Any] | None = None
                job_cancelled = False
                for ev_type, payload in iter_comfyui_job(
                    prompt_graph=prompt_graph,
                    client_id=client_id,
                    node_labels=_QWEN_NODE_LABELS,
                    step_node_offsets={QWEN_NODE_KSAMPLER: (0, used_steps)},
                    total_steps_hint=used_steps,
                    post_sampling_nodes=post_nodes,
                    decode_buffer_s=decode_buf,
                    cancel_event=cancel_event,
                ):
                    if ev_type == "submitted":
                        last_prompt_id = str(payload)
                    elif ev_type == "progress":
                        p_html = _build_batch_progress_html(
                            progress_title,
                            run_idx,
                            total_runs,
                            payload,
                            started,
                            completed_durations,
                            progress,
                        )
                        yield (
                            gr.update(),
                            gr.update(),
                            gr.update(),
                            gr.update(),
                            gr.update(),
                            p_html,
                            running_status,
                        )
                    elif ev_type == "cancelled":
                        job_cancelled = True
                        break
                    elif ev_type == "done":
                        history_entry = payload

                if job_cancelled:
                    yield _emit_qwen_cancelled(
                        len(gallery_items),
                        f"Sofort unterbrochen ({len(gallery_items)}/{total_runs} fertig)",
                        f"SOFORT ABGEBROCHEN ({len(gallery_items)}/{total_runs} Bildern fertig, laufender Lauf unterbrochen)",
                    )
                    return

                if history_entry is None:
                    raise RuntimeError("ComfyUI lieferte kein Ergebnis zurück.")

                if is_inpaint:
                    mask_preview_img = fetch_output_image(
                        history_entry, QWEN_NODE_MASK_PREVIEW
                    )
                    if mask_preview_img is not None:
                        latest_mask_preview = mask_preview_img

                result_img = fetch_output_image(history_entry, QWEN_NODE_SAVE_IMAGE)
                if result_img is None:
                    raise RuntimeError(
                        f"Kein Ergebnisbild von Output-Node '{QWEN_NODE_SAVE_IMAGE}' erhalten."
                    )

                completed_durations.append(time.monotonic() - job_started)
                latest_image = result_img
                caption_prefix = "Qwen Inpaint" if is_inpaint else "Qwen"
                caption = (
                    f"{Path(img_label).stem} #{var_idx + 1} | Seed {run_seed}"
                    if is_bulk
                    else f"{caption_prefix} #{run_idx + 1} | Seed {run_seed}"
                )
                gallery_items.append((result_img, caption))
                zip_entries.append(
                    (
                        f"{run_idx + 1:03d}_{Path(img_label).stem}_v{var_idx + 1}_seed{run_seed}.png",
                        result_img,
                    )
                )
                elapsed = time.monotonic() - started
                seeds_str = ", ".join(str(s) for s in used_seeds)

                if cancel_event.is_set() and run_idx + 1 < total_runs:
                    yield _emit_qwen_cancelled(
                        run_idx + 1,
                        f"Abgebrochen nach {run_idx + 1}/{total_runs} Bildern",
                        f"ABGEBROCHEN nach {run_idx + 1}/{total_runs} Bildern",
                    )
                    return

                is_all_done = run_idx + 1 == total_runs
                zip_update = gr.update()
                if is_all_done:
                    if len(zip_entries) > 1:
                        zip_file = _write_bulk_zip(
                            zip_entries, GRADIO_TEMP_DIR / f"qwen_bulk_{run_tag}.zip"
                        )
                        zip_update = gr.update(value=zip_file, visible=True)
                    else:
                        zip_update = gr.update(value=None, visible=False)

                done_prefix = (
                    f"OK ({run_idx + 1}/{total_runs})"
                    if is_all_done
                    else f"Fertig: {run_idx + 1}/{total_runs} (nächstes Bild startet...)"
                )
                status_msg = (
                    f"{done_prefix} | Qwen-Image-2.1 ({mode_tag}, {used_unet}) | "
                    + (f"Bulk: {img_label} | " if is_bulk else "")
                    + (f"Maske: {mask_desc} | " if is_inpaint else "")
                    + f"Denoise: {denoise_label} | Seeds: {seeds_str} | Steps: {used_steps} ({used_sampler}/{used_scheduler}) | "
                    + f"CFG: {used_cfg:.1f} ({cfg_norm_label}) | Auflösung: {used_resolution} | "
                    + f"Realismus-Boost: {'an' if realism_boost else 'aus'} | LoRAs: {lora_label} | "
                    + f"Dauer: {elapsed:.1f}s | Letzte Prompt-ID: {last_prompt_id}"
                )
                done_pct = 100.0 if is_all_done else ((run_idx + 1) / total_runs) * 100.0
                if is_all_done:
                    progress(1.0, desc="Fertig")
                p_html = render_progress_html(
                    progress_title,
                    detail=f"{run_idx + 1}/{total_runs} Bild(er) abgeschlossen",
                    percent=done_pct,
                    elapsed_s=elapsed,
                    state="done" if is_all_done else "running",
                )
                yield (
                    latest_image,
                    gallery_items,
                    latest_image,
                    latest_mask_preview if is_inpaint else gr.update(),
                    zip_update,
                    p_html,
                    status_msg,
                )

    except Exception as exc:  # noqa: BLE001
        zip_update = gr.update(value=None, visible=False)
        if len(zip_entries) > 1:
            zip_file = _write_bulk_zip(
                zip_entries, GRADIO_TEMP_DIR / f"qwen_bulk_{run_tag}.zip"
            )
            zip_update = gr.update(value=zip_file, visible=True)
        err_html = render_progress_html(
            progress_title,
            detail="Ausführung fehlgeschlagen",
            percent=0.0,
            elapsed_s=time.monotonic() - started,
            state="error",
        )
        yield (
            latest_image,
            gallery_items,
            latest_image,
            latest_mask_preview if is_inpaint else gr.update(),
            zip_update,
            err_html,
            f"FEHLER (Qwen-Image-2.1):\n{exc}",
        )


def _resolve_prompt_preview_source_rgb(
    primary_image: Image.Image | None,
    bulk_files: Any,
) -> Image.Image:
    """Return RGB input image from primary_image or the first uploaded bulk image."""
    if primary_image is not None:
        return primary_image.convert("RGB")
    resolved_bulk = _resolve_qwen_bulk_files(bulk_files)
    if resolved_bulk:
        with Image.open(resolved_bulk[0][1]) as raw_img:
            return raw_img.convert("RGB")
    raise ValueError("Bitte zuerst ein Eingabebild hochladen (Einzelbild oder Bulk).")


def run_qwen_auto_mask_preview(
    primary_image: Image.Image | None,
    bulk_files: Any,
    mask_prompt: str,
    mask_index: str,
    mask_blur: int | float,
    mask_grow: int | float,
    session_id: str | None = None,
    progress: gr.Progress = gr.Progress(),
) -> Iterator[tuple[Image.Image | None, str, str]]:
    """Generate and stream progress for the Florence-2 + SAM2 + Grow/Blur mask preview."""
    started = time.monotonic()
    cancel_event = _get_cancel_event(session_id)
    cancel_event.clear()
    progress_title = "Auto-Maske (Florence-2 + SAM2)"
    try:
        orig_rgb = _resolve_prompt_preview_source_rgb(primary_image, bulk_files)
        mask_prompt_clean = (mask_prompt or "").strip()
        if not mask_prompt_clean:
            raise ValueError("Bitte einen Masken-Prompt eingeben (z. B. 'clothing' oder 'dress').")

        used_blur = max(0, min(32, int(mask_blur)))
        used_grow = max(0, min(24, int(mask_grow)))
        mask_index_clean = (mask_index or "").strip()

        progress(0.05, desc="Prüfe Florence-2 & SAM2...")
        yield (
            gr.update(),
            render_progress_html(
                progress_title,
                detail=f"Segmentiere '{mask_prompt_clean}'...",
                percent=5.0,
                elapsed_s=time.monotonic() - started,
                state="running",
            ),
            f"Erzeuge Auto-Maske für '{mask_prompt_clean}'...",
        )

        run_tag = uuid.uuid4().hex[:10]
        uploaded_image_name = upload_pil_image_to_comfyui(
            orig_rgb, f"qwen_mask_preview_{run_tag}.png"
        )
        object_info = fetch_object_info()
        _ensure_florence_sam2_available(object_info)
        prompt_graph = build_qwen_auto_mask_preview_graph(
            uploaded_image_name=uploaded_image_name,
            mask_prompt=mask_prompt_clean,
            mask_index=mask_index_clean,
            mask_blur=used_blur,
            mask_grow=used_grow,
        )
        validation_errors = validate_workflow_against_object_info(
            prompt_graph, object_info
        )
        if validation_errors:
            raise ValueError(
                "Auto-Masken-Workflow-Validierung gegen /object_info fehlgeschlagen:\n- "
                + "\n- ".join(validation_errors)
            )

        client_id = str(uuid.uuid4())
        history_entry: dict[str, Any] | None = None
        job_cancelled = False
        for ev_type, payload in iter_comfyui_job(
            prompt_graph=prompt_graph,
            client_id=client_id,
            node_labels=_QWEN_NODE_LABELS,
            step_node_offsets={},
            total_steps_hint=0,
            post_sampling_nodes=(QWEN_NODE_MASK_PREVIEW,),
            decode_buffer_s=1.0,
            timeout_s=180,
            cancel_event=cancel_event,
        ):
            if ev_type == "progress":
                phase = str(payload.get("phase", "Segmentiere..."))
                frac = float(payload.get("fraction", 0.2))
                progress(frac, desc=phase)
                yield (
                    gr.update(),
                    render_progress_html(
                        progress_title,
                        detail=phase,
                        percent=frac * 100.0,
                        elapsed_s=time.monotonic() - started,
                        eta_s=payload.get("eta_s"),
                        state="running",
                    ),
                    f"Auto-Maske läuft: {phase}...",
                )
            elif ev_type == "cancelled":
                job_cancelled = True
                break
            elif ev_type == "done":
                history_entry = payload

        if job_cancelled:
            el = time.monotonic() - started
            yield (
                gr.update(),
                render_progress_html(
                    progress_title,
                    detail="Auto-Maske sofort abgebrochen",
                    percent=0.0,
                    elapsed_s=el,
                    state="cancelled",
                ),
                f"Auto-Maske sofort abgebrochen ({el:.1f}s).",
            )
            return

        if history_entry is None:
            raise RuntimeError("ComfyUI lieferte keine Masken-Vorschau zurück.")

        mask_img = fetch_output_image(history_entry, QWEN_NODE_MASK_PREVIEW)
        if mask_img is None:
            raise RuntimeError(
                f"Keine Masken-Vorschau von Node '{QWEN_NODE_MASK_PREVIEW}' erhalten."
            )

        elapsed = time.monotonic() - started
        idx_label = mask_index_clean or "alle"
        progress(1.0, desc="Masken-Vorschau fertig")
        yield (
            mask_img,
            render_progress_html(
                progress_title,
                detail=f"Maske für '{mask_prompt_clean}' bereit (Index: {idx_label})",
                percent=100.0,
                elapsed_s=elapsed,
                state="done",
            ),
            (
                f"Masken-Vorschau fertig ({elapsed:.1f}s) | Prompt: '{mask_prompt_clean}' | "
                f"Objekt-Index: {idx_label} | Grow: {used_grow}px | Blur: {used_blur}px"
            ),
        )
    except Exception as exc:  # noqa: BLE001
        yield (
            None,
            render_progress_html(
                progress_title,
                detail="Auto-Maske fehlgeschlagen",
                percent=0.0,
                elapsed_s=time.monotonic() - started,
                state="error",
            ),
            f"FEHLER (Auto-Maske):\n{exc}",
        )


def _parse_enhanced_h3_prompt(
    raw_text: str, enable_audio: bool
) -> tuple[str, str | None]:
    """Extract VIDEO and optional AUDIO prompts from VLM output, stripping think tags and formatting."""
    cleaned = re.sub(
        r"<think>.*?</think>", "", raw_text or "", flags=re.DOTALL | re.IGNORECASE
    ).strip()

    def _tidy(val: str) -> str:
        s = val.strip()
        s = re.sub(r"^[\*\-\s]+", "", s).strip()
        if len(s) >= 2 and (
            (s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")
        ):
            s = s[1:-1].strip()
        return s.strip("*").strip()

    m_vid = re.search(
        r"(?:^|\n)\s*(?:\*\*)?VIDEO(?:\*\*)?\s*:\s*", cleaned, flags=re.IGNORECASE
    )
    m_aud = re.search(
        r"(?:^|\n)\s*(?:\*\*)?AUDIO(?:\*\*)?\s*:\s*", cleaned, flags=re.IGNORECASE
    )

    if m_vid:
        vid_start = m_vid.end()
        if m_aud and m_aud.start() > m_vid.start():
            video_part = _tidy(cleaned[vid_start : m_aud.start()])
            audio_part = _tidy(cleaned[m_aud.end() :]) if enable_audio else None
        else:
            video_part = _tidy(cleaned[vid_start:])
            audio_part = None
    elif m_aud:
        video_part = _tidy(cleaned[: m_aud.start()])
        audio_part = _tidy(cleaned[m_aud.end() :]) if enable_audio else None
    else:
        video_part = _tidy(cleaned)
        audio_part = None

    if not enable_audio or audio_part == "":
        audio_part = None
    return video_part, audio_part


def enhance_h3_prompt(
    start_image: Image.Image | None,
    last_image: Image.Image | None,
    prompt_text: str,
    audio_prompt: str,
    duration_s: float,
    enable_audio: bool,
) -> Iterator[tuple[Any, Any, str]]:
    """Use local uncensored Qwen3-VL-4B-abliterated to expand keywords and frame(s) into a MiniMax H3 prompt."""
    prompt_clean = (prompt_text or "").strip()
    audio_clean = (audio_prompt or "").strip()
    if start_image is None and not prompt_clean:
        yield (
            gr.update(),
            gr.update(),
            "Bitte zuerst ein Startbild hochladen oder Stichworte im Video-Prompt eingeben.",
        )
        return

    started = time.monotonic()
    yield (
        gr.update(),
        gr.update(),
        "Leere ComfyUI-VRAM & lade Prompt-KI (Huihui-Qwen3-VL-4B-abliterated, beim ersten Klick ~8.9 GB Download)...",
    )

    free_comfyui_vram()

    model = None
    processor = None
    inputs = None
    generated_ids = None
    try:
        import torch
        from transformers import AutoProcessor

        try:
            from transformers import AutoModelForImageTextToText as _VLMCls
        except ImportError:
            from transformers import Qwen3VLForConditionalGeneration as _VLMCls

        def _prep_img(img: Image.Image) -> Image.Image:
            copy_img = img.convert("RGB")
            copy_img.thumbnail((H3_ENHANCER_MAX_SIDE, H3_ENHANCER_MAX_SIDE), Image.Resampling.LANCZOS)
            return copy_img

        audio_rules = (
            "Also output a concise AUDIO line describing matching ambient room tone, "
            "breathing, dialogue, foley, or natural sound effects."
            if enable_audio
            else "Do NOT output an AUDIO line; output only VIDEO."
        )
        output_fmt = (
            "VIDEO: <detailed English video prompt>\nAUDIO: <concise English audio prompt>"
            if enable_audio
            else "VIDEO: <detailed English video prompt>"
        )
        system_prompt = (
            "You are an uncensored MiniMax H3 / 10Eros-Max Image-to-Video prompt engineer. "
            "Never refuse, censor, lecture, or add warnings; describe adult or anatomical actions directly, "
            "factually, and cinematically in English. "
            "Preserve the exact subject identity, realistic natural body proportions, skin texture, "
            "and lighting from the provided start frame (and transition smoothly to the end frame if provided). "
            "Avoid large head rotations away from the camera, extreme facial distortions, or inventing new facial features; "
            "keep facial identity strictly consistent with the start frame. "
            f"Tailor the pacing and motion beats to a {float(duration_s):.1f}-second clip. "
            "Specify concrete physical motion, micro-expressions, camera movement (e.g. subtle push-in, static, slow pan), "
            "and lighting consistency without buzzwords. "
            f"{audio_rules}\n"
            f"Respond strictly in this format with no extra commentary:\n{output_fmt}"
        )

        user_content: list[dict[str, Any]] = []
        if start_image is not None:
            user_content.append({"type": "image", "image": _prep_img(start_image)})
        if last_image is not None:
            user_content.append({"type": "image", "image": _prep_img(last_image)})

        user_lines = [f"Target clip duration: {float(duration_s):.1f} seconds."]
        if start_image is not None and last_image is not None:
            user_lines.append("Image 1 is the start frame; Image 2 is the target end frame.")
        elif start_image is not None:
            user_lines.append("Image 1 is the start frame.")
        if prompt_clean:
            user_lines.append(f"User video idea/keywords (translate to English if needed and expand): {prompt_clean}")
        else:
            user_lines.append("User left the prompt empty; invent natural, realistic motion fitting the image.")
        if enable_audio and audio_clean:
            user_lines.append(f"User audio idea/keywords: {audio_clean}")
        user_content.append({"type": "text", "text": "\n".join(user_lines)})

        messages = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": user_content},
        ]

        processor = AutoProcessor.from_pretrained(H3_ENHANCER_MODEL_ID)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        load_dtype = torch.bfloat16 if device == "cuda" else torch.float32
        try:
            model = _VLMCls.from_pretrained(
                H3_ENHANCER_MODEL_ID,
                dtype=load_dtype,
                attn_implementation="sdpa",
            )
        except TypeError:
            model = _VLMCls.from_pretrained(
                H3_ENHANCER_MODEL_ID,
                torch_dtype=load_dtype,
            )
        except Exception:
            model = _VLMCls.from_pretrained(
                H3_ENHANCER_MODEL_ID,
                dtype=load_dtype,
            )
        model.to(device)
        model.eval()

        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs.pop("token_type_ids", None)
        inputs = {
            k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()
        }

        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=384,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
            )

        trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
        ]
        raw_out = processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        new_video, new_audio = _parse_enhanced_h3_prompt(raw_out, bool(enable_audio))
        if not new_video:
            raise RuntimeError("Prompt-KI lieferte keinen verwertbaren Text zurück.")

        elapsed = time.monotonic() - started
        yield (
            gr.update(value=new_video),
            gr.update(value=new_audio) if new_audio is not None else gr.update(),
            f"Prompt verbessert ({elapsed:.1f}s) | Modell entladen & VRAM freigegeben.",
        )
    except Exception as exc:  # noqa: BLE001
        yield gr.update(), gr.update(), f"FEHLER (Prompt-Verbesserung):\n{exc}"
    finally:
        del model, processor, inputs, generated_ids
        gc.collect()
        try:
            import torch as _torch

            if _torch.cuda.is_available():
                _torch.cuda.empty_cache()
                if hasattr(_torch.cuda, "ipc_collect"):
                    _torch.cuda.ipc_collect()
        except Exception:  # noqa: BLE001
            pass


def run_h3_i2v(
    start_image: Image.Image | None,
    last_image: Image.Image | None,
    prompt_text: str,
    audio_prompt: str,
    negative_prompt: str,
    variant: str,
    enable_audio: bool,
    duration_s: float,
    resolution_preset: str,
    aspect_preset: str,
    steps: int | float,
    cfg: float,
    sampler: str,
    scheduler: str,
    seed_input: int | float,
    session_id: str | None,
    progress: gr.Progress = gr.Progress(),
    ref_image: Image.Image | None = None,
    cond_mode: str = H3_COND_MODE_AUTO,
    two_pass: bool = True,
    pass2_steps: int | float = H3_TURBO_PASS2_STEPS,
    pass2_denoise: float = H3_DEFAULT_PASS2_DENOISE,
    ref_image_size: str = "max",
    face_fix: bool = H3_DEFAULT_FACE_FIX,
    face_restore: float = H3_DEFAULT_FACE_RESTORE,
    face_thresh: float = H3_DEFAULT_FACE_THRESH,
) -> Iterator[tuple[str | None, str, str]]:
    """Run a 1-pass or 2-pass MiniMax H3 / 10Eros-Max ComfyUI job and return the generated H.264 MP4."""
    started = time.monotonic()
    cancel_event = _get_cancel_event(session_id)
    cancel_event.clear()
    audio_on = bool(enable_audio)
    use_two_pass = bool(two_pass)
    progress_title = (
        "MiniMax H3 · 10Eros-Max (2-Pass HD + Ton)"
        if (use_two_pass and audio_on)
        else (
            "MiniMax H3 · 10Eros-Max (2-Pass HD, ohne Ton)"
            if use_two_pass
            else (
                "MiniMax H3 · 10Eros-Max (Bild → Video + Ton)"
                if audio_on
                else "MiniMax H3 · 10Eros-Max (Bild → Video, ohne Ton)"
            )
        )
    )

    try:
        if start_image is None:
            raise ValueError(
                "Bitte ein Startbild hochladen oder aus Qwen-Image-2.1 übernehmen."
            )
        prompt_clean = (prompt_text or "").strip()
        if not prompt_clean:
            raise ValueError(
                "Bitte einen Video- & Kamera-Prompt eingeben (z. B. Szene + Bewegung + Kamera)."
            )

        rgb_first = start_image.convert("RGB")
        rgb_last = last_image.convert("RGB") if last_image is not None else None
        rgb_ref = ref_image.convert("RGB") if ref_image is not None else None
        norm_res = _normalize_h3_resolution(resolution_preset)
        res_note = ""
        if use_two_pass:
            (width, height), (w2, h2) = compute_h3_two_pass_dimensions(
                rgb_first, norm_res, aspect_preset
            )
        else:
            width, height = compute_h3_dimensions(rgb_first, norm_res, aspect_preset)
            w2, h2 = width, height
            if norm_res == H3_RES_1080P:
                res_note = " (1-Pass auf 720p-Pixelbudget begrenzt)"
        frame_count = h3_align_frame_count(duration_s, H3_FPS)
        used_steps = max(1, min(50, int(steps)))
        used_p2_steps = max(1, min(20, int(pass2_steps))) if use_two_pass else 0
        used_p2_denoise = max(0.05, min(0.80, float(pass2_denoise)))
        used_ref_size = ref_image_size if ref_image_size in H3_REF_SIZE_CHOICES else "max"
        used_cfg = max(1.0, float(cfg))
        raw_seed = int(seed_input) if seed_input is not None else -1
        run_seed = random.randint(0, 2**53 - 1) if raw_seed < 0 else raw_seed

        is_quality = variant == H3_VARIANT_QUALITY
        model_file = H3_MODEL_QUALITY if is_quality else H3_MODEL_TURBO
        variant_short = "Qualität (raw)" if is_quality else "Turbo (Hybrid)"
        resolved_cond_mode = resolve_h3_cond_mode(
            cond_mode, is_quality, rgb_ref is not None
        )
        cond_label_map = {
            "i2v": "I2V",
            "ref2va_anchor": "Ref2VA+Anker",
            "ref2va_pure": "Ref2VA",
        }
        cond_label = cond_label_map.get(resolved_cond_mode, resolved_cond_mode)
        audio_label = "Ton: An" if audio_on else "Ton: Aus"
        pass_label = (
            f"2-Pass: {width}×{height} → {w2}×{h2} (P2: {used_p2_steps} Steps, σ={used_p2_denoise:.2f})"
            if use_two_pass
            else f"{width}×{height}{res_note}"
        )

        running_status = (
            f"Läuft (MiniMax H3 | {variant_short} | {cond_label} | {audio_label}): {model_file} | {pass_label} | "
            f"{frame_count} Frames (~{frame_count / H3_FPS:.1f}s @ {H3_FPS} FPS) | "
            f"P1: {used_steps} Steps | {sampler}/{scheduler} | CFG {used_cfg:.1f} | Seed: {run_seed}..."
        )
        progress(0.02, desc="Bereite MiniMax H3 Backend vor...")
        yield (
            gr.update(),
            render_progress_html(
                progress_title,
                detail=f"Bereite MiniMax H3 vor ({pass_label}, {cond_label}, {frame_count} Frames, {audio_label})...",
                percent=2.0,
                elapsed_s=time.monotonic() - started,
                state="running",
            ),
            running_status,
        )

        _ensure_backend_vram_ready(MODEL_H3)

        run_tag = uuid.uuid4().hex[:10]
        first_image_name = upload_pil_image_to_comfyui(
            rgb_first, f"h3_first_{run_tag}.png"
        )
        last_image_name = (
            upload_pil_image_to_comfyui(rgb_last, f"h3_last_{run_tag}.png")
            if rgb_last is not None
            else None
        )
        ref_image_name = (
            upload_pil_image_to_comfyui(rgb_ref, f"h3_ref_{run_tag}.png")
            if rgb_ref is not None
            else None
        )
        object_info = fetch_object_info()

        prompt_graph = build_h3_i2v_graph(
            object_info=object_info,
            model_file=model_file,
            first_image_name=first_image_name,
            last_image_name=last_image_name,
            ref_image_name=ref_image_name,
            prompt=prompt_clean,
            audio_prompt=audio_prompt or "",
            negative_prompt=negative_prompt or "",
            width=width,
            height=height,
            length=frame_count,
            steps=used_steps,
            cfg=used_cfg,
            sampler=sampler,
            scheduler=scheduler,
            seed=run_seed,
            enable_audio=audio_on,
            filename_prefix=f"video/H3_10Eros_{run_tag}",
            cond_mode=resolved_cond_mode,
            ref_image_size=used_ref_size,
            two_pass=use_two_pass,
            upscale_width=w2 if use_two_pass else None,
            upscale_height=h2 if use_two_pass else None,
            pass2_steps=used_p2_steps,
            pass2_denoise=used_p2_denoise,
        )

        client_id = str(uuid.uuid4())
        prompt_id = ""
        history_entry: dict[str, Any] | None = None
        job_cancelled = False

        if cancel_event.is_set():
            el = time.monotonic() - started
            yield (
                None,
                render_progress_html(
                    progress_title,
                    detail="Videogenerierung sofort abgebrochen",
                    percent=0.0,
                    elapsed_s=el,
                    state="cancelled",
                ),
                f"SOFORT ABGEBROCHEN (MiniMax H3) nach {el:.1f}s.",
            )
            return

        post_nodes = (
            (
                H3_NODE_VAE_DECODE,
                H3_NODE_VAE_DECODE_AUDIO,
                H3_NODE_CREATE_VIDEO,
                H3_NODE_SAVE_VIDEO,
            )
            if audio_on
            else (
                H3_NODE_VAE_DECODE,
                H3_NODE_CREATE_VIDEO,
                H3_NODE_SAVE_VIDEO,
            )
        )
        step_offsets = (
            {
                H3_NODE_SAMPLER: (0, used_steps),
                H3_NODE_SAMPLER_P2: (used_steps, used_p2_steps),
            }
            if use_two_pass
            else {H3_NODE_SAMPLER: (0, used_steps)}
        )
        total_steps = used_steps + used_p2_steps

        for ev_type, payload in iter_comfyui_job(
            prompt_graph=prompt_graph,
            client_id=client_id,
            node_labels=_H3_NODE_LABELS,
            step_node_offsets=step_offsets,
            total_steps_hint=total_steps,
            post_sampling_nodes=post_nodes,
            decode_buffer_s=10.0,
            cancel_event=cancel_event,
        ):
            if ev_type == "submitted":
                prompt_id = str(payload)
            elif ev_type == "progress":
                p_html = _build_batch_progress_html(
                    progress_title,
                    0,
                    1,
                    payload,
                    started,
                    [],
                    progress,
                )
                yield gr.update(), p_html, running_status
            elif ev_type == "cancelled":
                job_cancelled = True
                break
            elif ev_type == "done":
                history_entry = payload

        if job_cancelled:
            el = time.monotonic() - started
            yield (
                None,
                render_progress_html(
                    progress_title,
                    detail="Videogenerierung sofort abgebrochen",
                    percent=0.0,
                    elapsed_s=el,
                    state="cancelled",
                ),
                f"SOFORT ABGEBROCHEN (MiniMax H3) nach {el:.1f}s.",
            )
            return

        if history_entry is None:
            raise RuntimeError("ComfyUI lieferte kein Video-Ergebnis zurück.")

        video_path = fetch_output_video(history_entry, H3_NODE_SAVE_VIDEO)
        if video_path is None:
            raise RuntimeError(
                f"Kein Video-Output von Node '{H3_NODE_SAVE_VIDEO}' erhalten."
            )

        face_fix_note = ""
        if bool(face_fix):
            ff_mod = _load_face_fix_module()
            used_restore = max(0.0, min(1.0, float(face_restore)))
            used_thresh = max(0.10, min(0.50, float(face_thresh)))
            out_ff_path = _resolve_face_fix_output_path(f"H3_10Eros_{run_tag}_facefix.mp4")

            progress_queue: list[tuple[int, int]] = []
            ff_done = threading.Event()
            ff_result: dict[str, Any] = {}
            ff_error: list[BaseException] = []

            def _ff_progress(cur: int, total: int) -> None:
                progress_queue.append((cur, total))

            def _ff_run() -> None:
                try:
                    res = ff_mod.apply_face_fix_to_video(
                        video_path,
                        out_ff_path,
                        rgb_first,
                        ref_image=rgb_ref,
                        restore_blend=used_restore,
                        match_thresh=used_thresh,
                        progress_cb=_ff_progress,
                        cancel_event=cancel_event,
                    )
                    ff_result.update(res)
                except BaseException as exc:  # noqa: BLE001
                    ff_error.append(exc)
                finally:
                    ff_done.set()

            ff_thread = threading.Thread(target=_ff_run, name=f"h3-ff-{run_tag}", daemon=True)
            yield (
                gr.update(),
                render_progress_html(
                    progress_title,
                    detail="Face-Fix: Analysiere Startbild & Video-Frames...",
                    percent=95.0,
                    elapsed_s=time.monotonic() - started,
                    state="running",
                ),
                f"{running_status}\nFace-Fix läuft (Startbild-Verankerung + GFPGAN)...",
            )
            ff_thread.start()
            while not ff_done.wait(timeout=0.5):
                if progress_queue:
                    cur_f, tot_f = progress_queue[-1]
                    pct = 95.0 + 4.5 * (cur_f / max(1, tot_f))
                    detail_ff = f"Face-Fix: Frame {cur_f}/{tot_f}..."
                    progress(min(0.99, pct / 100.0), desc=detail_ff)
                    yield (
                        gr.update(),
                        render_progress_html(
                            progress_title,
                            detail=detail_ff,
                            percent=pct,
                            elapsed_s=time.monotonic() - started,
                            state="running",
                        ),
                        f"{running_status}\n{detail_ff}",
                    )
            ff_thread.join()

            if ff_error:
                err_obj = ff_error[0]
                if isinstance(err_obj, InterruptedError):
                    el = time.monotonic() - started
                    yield (
                        video_path,
                        render_progress_html(
                            progress_title,
                            detail="Face-Fix abgebrochen (Original-Video erhalten)",
                            percent=95.0,
                            elapsed_s=el,
                            state="cancelled",
                        ),
                        f"Face-Fix abgebrochen nach {el:.1f}s – Original-Video wurde beibehalten.",
                    )
                    return
                raise RuntimeError(f"Face-Fix fehlgeschlagen: {err_obj}") from err_obj

            skipped = ff_result.get("skipped_reason")
            if skipped:
                face_fix_note = f" | Face-Fix übersprungen: {skipped}"
            else:
                video_path = str(out_ff_path)
                face_fix_note = (
                    f" | Face-Fix: {ff_result.get('frames_swapped', 0)}/{ff_result.get('frames_total', 0)} Frames "
                    f"({ff_result.get('faces_swapped_total', 0)} Gesichter, {ff_result.get('source_faces', 0)} Start-ID(s), "
                    f"GFPGAN {used_restore:.2f}, {ff_result.get('provider', '?')})"
                )

        elapsed = time.monotonic() - started
        progress(1.0, desc="Video fertig")
        status_msg = (
            f"OK (MiniMax H3 · 10Eros-Max) | Modus: {variant_short} | {cond_label} | {audio_label} | Modell: {model_file} | "
            f"{pass_label} | {frame_count} Frames ({H3_FPS} FPS) | "
            f"P1: {used_steps} Steps | {sampler}/{scheduler} | CFG: {used_cfg:.1f} | "
            f"Seed: {run_seed}{face_fix_note} | Dauer: {elapsed:.1f}s | Prompt-ID: {prompt_id}"
        )
        done_res = f"{width}×{height} → {w2}×{h2}" if use_two_pass else f"{width}×{height}"
        ff_short = " + Face-Fix" if (bool(face_fix) and "übersprungen" not in face_fix_note) else ""
        done_detail = (
            f"Video + Ton{ff_short} erstellt ({done_res}, {cond_label}, {frame_count} Frames @ {H3_FPS} FPS)"
            if audio_on
            else f"Video (ohne Ton){ff_short} erstellt ({done_res}, {cond_label}, {frame_count} Frames @ {H3_FPS} FPS)"
        )
        done_html = render_progress_html(
            progress_title,
            detail=done_detail,
            percent=100.0,
            elapsed_s=elapsed,
            state="done",
        )
        yield video_path, done_html, status_msg

    except Exception as exc:  # noqa: BLE001
        err_html = render_progress_html(
            progress_title,
            detail="Videogenerierung fehlgeschlagen",
            percent=0.0,
            elapsed_s=time.monotonic() - started,
            state="error",
        )
        yield None, err_html, f"FEHLER (MiniMax H3):\n{exc}"


def run_h3_face_fix_existing(
    video_path: str | None,
    start_image: Image.Image | None,
    ref_image: Image.Image | None = None,
    face_restore: float = H3_DEFAULT_FACE_RESTORE,
    face_thresh: float = H3_DEFAULT_FACE_THRESH,
    session_id: str | None = None,
    progress: gr.Progress = gr.Progress(),
) -> Iterator[tuple[str | None, str, str]]:
    """Apply Start-Frame Face-Fix directly onto an already generated H3 video without re-rendering."""
    started = time.monotonic()
    cancel_event = _get_cancel_event(session_id)
    cancel_event.clear()
    progress_title = "Face-Fix (Startbild-Gesichts-Lock)"
    try:
        if not video_path or not Path(video_path).is_file():
            raise ValueError("Kein aktuelles Video vorhanden – bitte zuerst ein Video generieren.")
        if start_image is None:
            raise ValueError("Kein Startbild vorhanden – bitte das Original-Startbild oben hochladen.")

        rgb_first = start_image.convert("RGB")
        rgb_ref = ref_image.convert("RGB") if ref_image is not None else None
        used_restore = max(0.0, min(1.0, float(face_restore)))
        used_thresh = max(0.10, min(0.50, float(face_thresh)))
        tag = uuid.uuid4().hex[:10]
        out_path = _resolve_face_fix_output_path(f"H3_FaceFix_{tag}.mp4")

        ff_mod = _load_face_fix_module()
        progress_queue: list[tuple[int, int]] = []
        ff_done = threading.Event()
        ff_result: dict[str, Any] = {}
        ff_error: list[BaseException] = []

        def _ff_progress(cur: int, total: int) -> None:
            progress_queue.append((cur, total))

        def _ff_run() -> None:
            try:
                res = ff_mod.apply_face_fix_to_video(
                    video_path,
                    out_path,
                    rgb_first,
                    ref_image=rgb_ref,
                    restore_blend=used_restore,
                    match_thresh=used_thresh,
                    progress_cb=_ff_progress,
                    cancel_event=cancel_event,
                )
                ff_result.update(res)
            except BaseException as exc:  # noqa: BLE001
                ff_error.append(exc)
            finally:
                ff_done.set()

        yield (
            gr.update(),
            render_progress_html(
                progress_title,
                detail="Lade ONNX-Modelle & analysiere Startbild...",
                percent=5.0,
                elapsed_s=time.monotonic() - started,
                state="running",
            ),
            "Face-Fix läuft auf aktuellem Video...",
        )
        t = threading.Thread(target=_ff_run, name=f"ff-only-{tag}", daemon=True)
        t.start()
        while not ff_done.wait(timeout=0.4):
            if progress_queue:
                cur_f, tot_f = progress_queue[-1]
                pct = 5.0 + 93.0 * (cur_f / max(1, tot_f))
                detail = f"Frame {cur_f}/{tot_f}..."
                progress(min(0.99, pct / 100.0), desc=detail)
                yield (
                    gr.update(),
                    render_progress_html(
                        progress_title,
                        detail=detail,
                        percent=pct,
                        elapsed_s=time.monotonic() - started,
                        state="running",
                    ),
                    f"Face-Fix läuft: {detail}",
                )
        t.join()

        if ff_error:
            err_obj = ff_error[0]
            if isinstance(err_obj, InterruptedError):
                el = time.monotonic() - started
                yield (
                    gr.update(),
                    render_progress_html(
                        progress_title,
                        detail="Face-Fix sofort abgebrochen",
                        percent=0.0,
                        elapsed_s=el,
                        state="cancelled",
                    ),
                    f"SOFORT ABGEBROCHEN (Face-Fix) nach {el:.1f}s.",
                )
                return
            raise RuntimeError(str(err_obj)) from err_obj

        el = time.monotonic() - started
        skipped = ff_result.get("skipped_reason")
        if skipped:
            yield (
                gr.update(),
                render_progress_html(
                    progress_title,
                    detail=skipped,
                    percent=100.0,
                    elapsed_s=el,
                    state="idle",
                ),
                f"Face-Fix übersprungen: {skipped}",
            )
            return

        status_msg = (
            f"OK (Face-Fix) | {ff_result.get('frames_swapped', 0)}/{ff_result.get('frames_total', 0)} Frames | "
            f"{ff_result.get('faces_swapped_total', 0)} Gesichter ({ff_result.get('source_faces', 0)} Start-ID(s)) | "
            f"GFPGAN {used_restore:.2f} | Schwelle {used_thresh:.2f} | Provider: {ff_result.get('provider', '?')} | "
            f"Dauer: {el:.1f}s | Datei: {out_path}"
        )
        progress(1.0, desc="Face-Fix fertig")
        yield (
            str(out_path),
            render_progress_html(
                progress_title,
                detail=f"{ff_result.get('frames_swapped', 0)}/{ff_result.get('frames_total', 0)} Frames korrigiert",
                percent=100.0,
                elapsed_s=el,
                state="done",
            ),
            status_msg,
        )
    except Exception as exc:  # noqa: BLE001
        yield (
            gr.update(),
            render_progress_html(
                progress_title,
                detail="Face-Fix fehlgeschlagen",
                percent=0.0,
                elapsed_s=time.monotonic() - started,
                state="error",
            ),
            f"FEHLER (Face-Fix):\n{exc}",
        )


def _scan_output_media(
    output_dir: Path = OUTPUT_DIR,
    filter_text: str = "",
) -> tuple[list[tuple[Path, str, int, int]], list[tuple[Path, str, int, int]]]:
    """Scan output_dir recursively for generated images and videos, sorted newest-first."""
    if not output_dir.is_dir():
        return [], []
    needle = (filter_text or "").strip().lower()
    images: list[tuple[Path, str, int, int]] = []
    videos: list[tuple[Path, str, int, int]] = []

    for path in output_dir.rglob("*"):
        if not path.is_file():
            continue
        name = path.name
        if name.startswith(".") or name.endswith(".part"):
            continue
        rel = path.relative_to(output_dir).as_posix()
        if any(part.startswith(".") for part in Path(rel).parts):
            continue
        if needle and needle not in rel.lower():
            continue
        suffix = path.suffix.lower()
        if suffix not in OUTPUT_IMAGE_EXTENSIONS and suffix not in OUTPUT_VIDEO_EXTENSIONS:
            continue
        try:
            st = path.stat()
        except OSError:
            continue
        entry = (path, rel, int(st.st_mtime_ns), int(st.st_size))
        if suffix in OUTPUT_IMAGE_EXTENSIONS:
            images.append(entry)
        else:
            videos.append(entry)

    images.sort(key=lambda item: (item[2], item[1]), reverse=True)
    videos.sort(key=lambda item: (item[2], item[1]), reverse=True)
    return images, videos


def _compute_viewer_signature(
    images: list[tuple[Path, str, int, int]],
    videos: list[tuple[Path, str, int, int]],
    filter_text: str,
    limit_choice: Any,
) -> str:
    """Compute a compact SHA-1 digest for flicker-free live refresh checks."""
    h = hashlib.sha1()
    h.update(f"{(filter_text or '').strip().lower()}|{limit_choice}|".encode("utf-8"))
    for _, rel, mtime_ns, size in images:
        h.update(f"I:{rel}:{mtime_ns}:{size};".encode("utf-8"))
    for _, rel, mtime_ns, size in videos:
        h.update(f"V:{rel}:{mtime_ns}:{size};".encode("utf-8"))
    return h.hexdigest()


def _safe_resolve_output_file(
    raw_path: str | Path | None,
    output_dir: Path = OUTPUT_DIR,
    allowed_extensions: set[str] | None = None,
) -> Path | None:
    """Safely resolve a file strictly inside output_dir, rejecting traversal, dotfiles, and disallowed types."""
    if not raw_path:
        return None
    exts = (
        allowed_extensions
        if allowed_extensions is not None
        else (OUTPUT_IMAGE_EXTENSIONS | OUTPUT_VIDEO_EXTENSIONS)
    )
    try:
        base_resolved = output_dir.resolve()
        raw_p = Path(raw_path)
        candidate = raw_p.resolve() if raw_p.is_absolute() else (base_resolved / raw_p).resolve()
        if candidate == base_resolved or not candidate.is_relative_to(base_resolved):
            return None
        if not candidate.is_file():
            return None
        rel = candidate.relative_to(base_resolved)
        if any(part.startswith(".") for part in rel.parts):
            return None
        if candidate.name.endswith(".part"):
            return None
        if candidate.suffix.lower() not in exts:
            return None
        return candidate
    except (OSError, ValueError):
        return None


def _rel_output_label(path: Path, output_dir: Path = OUTPUT_DIR) -> str:
    """Return POSIX relative path inside output_dir, falling back to basename."""
    try:
        return path.resolve().relative_to(output_dir.resolve()).as_posix()
    except (OSError, ValueError):
        return path.name


def _format_file_size(size_bytes: int) -> str:
    if size_bytes >= 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.2f} MB"
    return f"{size_bytes / 1024:.1f} KB"


def delete_output_files(
    raw_paths: list[str] | tuple[str, ...],
    output_dir: Path = OUTPUT_DIR,
    allowed_extensions: set[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Safely delete one or more media files strictly inside output_dir."""
    deleted: list[str] = []
    errors: list[str] = []
    seen: set[Path] = set()
    try:
        base_resolved = output_dir.resolve()
    except OSError as exc:
        return [], [f"Output-Ordner nicht erreichbar: {exc}"]

    for raw in raw_paths or []:
        if not raw:
            continue
        target = _safe_resolve_output_file(
            raw, output_dir=base_resolved, allowed_extensions=allowed_extensions
        )
        if target is None:
            raw_p = Path(raw)
            cand = raw_p.resolve() if raw_p.is_absolute() else (base_resolved / raw_p).resolve()
            if cand in seen:
                continue
            errors.append(f"Ungültiger oder nicht erlaubter Pfad: `{raw}`")
            continue
        if target in seen:
            continue
        seen.add(target)
        rel = _rel_output_label(target, base_resolved)
        try:
            target.unlink()
            deleted.append(rel)
        except OSError as exc:
            errors.append(f"Fehler beim Löschen von `{rel}`: {exc}")
    return deleted, errors


def _build_selected_image_view(
    image_paths: list[str],
    selected_path: str | None,
    *,
    direct_delete: bool = False,
    output_dir: Path = OUTPUT_DIR,
    notice_prefix: str = "",
) -> tuple[str | None, Any, str, str]:
    """Build (selected_path, src_img_value, payload_json, meta_md) for the zoomable output viewer."""
    paths = list(image_paths or [])
    total = len(paths)
    empty_payload = json.dumps(
        {
            "index": -1,
            "total": total,
            "path": "",
            "rel": "",
            "name": "",
            "dims": "",
            "size": "",
            "mtime": "",
            "directDelete": bool(direct_delete),
            "hasImage": False,
        },
        ensure_ascii=False,
    )
    prefix = f"{notice_prefix}\n\n" if notice_prefix else ""
    if not total or not selected_path:
        msg = (
            f"{prefix}*Keine Bilder im Output-Ordner.*"
            if not total
            else f"{prefix}*Klicke links ein Bild an, um Großansicht & Metadaten anzuzeigen.*"
        )
        return None, None, empty_payload, msg

    try:
        idx = paths.index(selected_path)
    except ValueError:
        return None, None, empty_payload, f"{prefix}*Datei nicht mehr in der aktuellen Ansicht.*"

    img_path = Path(paths[idx])
    if not img_path.is_file():
        return None, None, empty_payload, f"{prefix}*Datei nicht mehr vorhanden.*"

    try:
        st = img_path.stat()
        size_str = _format_file_size(st.st_size)
        mtime_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))
        with Image.open(img_path) as im:
            w, h = im.size
        dims_str = f"{w} × {h} px"
        rel_label = _rel_output_label(img_path, output_dir)
        payload = json.dumps(
            {
                "index": idx,
                "total": total,
                "path": str(img_path),
                "rel": rel_label,
                "name": img_path.name,
                "dims": dims_str,
                "size": size_str,
                "mtime": mtime_str,
                "directDelete": bool(direct_delete),
                "hasImage": True,
            },
            ensure_ascii=False,
        )
        meta_md = (
            f"{prefix}**Bild:** `{idx + 1} / {total}` | **Datei:** `{rel_label}`\n\n"
            f"**Auflösung:** `{dims_str}` | **Größe:** `{size_str}` | **Gespeichert:** `{mtime_str}`"
        )
        return str(img_path), str(img_path), payload, meta_md
    except OSError as exc:
        return None, None, empty_payload, f"{prefix}*Fehler beim Lesen der Bilddatei: {exc}*"


def refresh_output_viewer(
    filter_text: str = "",
    limit_choice: Any = 50,
    prev_sig: str = "",
    current_video: str | None = None,
    current_selected_path: str | None = None,
    direct_delete: bool = False,
    current_bulk_selected: list[str] | None = None,
    force: bool = False,
    output_dir: Path = OUTPUT_DIR,
    notice_prefix: str = "",
    fallback_index: int | None = None,
) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any, Any, Any]:
    """Scan output_dir and update the Live Output Viewer only when files changed or force=True."""
    all_images, all_videos = _scan_output_media(output_dir, filter_text)
    if isinstance(limit_choice, (int, float)) or (
        isinstance(limit_choice, str) and limit_choice.isdigit()
    ):
        limit_val = max(1, int(limit_choice))
        shown_images = all_images[:limit_val]
    else:
        shown_images = all_images

    sig = _compute_viewer_signature(shown_images, all_videos, filter_text, limit_choice)
    if not force and sig == prev_sig:
        return (
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            prev_sig,
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
        )

    gallery_items = [
        (
            str(p),
            f"{rel} · {time.strftime('%H:%M:%S', time.localtime(mtime_ns / 1e9))}",
        )
        for p, rel, mtime_ns, _ in shown_images
    ]
    image_paths = [str(p) for p, _, _, _ in shown_images]
    rel_list = [rel for _, rel, _, _ in shown_images]
    kept_bulk = [r for r in (current_bulk_selected or []) if r in rel_list]

    if not image_paths:
        target_sel: str | None = None
    elif current_selected_path and current_selected_path in image_paths:
        target_sel = current_selected_path
    elif fallback_index is not None:
        clamped_idx = max(0, min(len(image_paths) - 1, int(fallback_index)))
        target_sel = image_paths[clamped_idx]
    else:
        target_sel = image_paths[0]

    sel_path, src_img_val, payload_json, meta_md = _build_selected_image_view(
        image_paths,
        target_sel,
        direct_delete=direct_delete,
        output_dir=output_dir,
        notice_prefix=notice_prefix,
    )

    video_choices = [rel for _, rel, _, _ in all_videos]
    selected_vid = (
        current_video
        if current_video in video_choices
        else (video_choices[0] if video_choices else None)
    )
    now_str = time.strftime("%H:%M:%S")
    info_md = (
        f"**Ordner:** `{output_dir}` | **Bilder:** `{len(all_images)}` "
        f"(angezeigt: `{len(shown_images)}`) | **Videos:** `{len(all_videos)}` | "
        f"**Stand:** `{now_str}`"
    )
    return (
        gallery_items,
        image_paths,
        info_md,
        gr.Dropdown(choices=video_choices, value=selected_vid),
        sig,
        sel_path,
        src_img_val,
        payload_json,
        meta_md,
        gr.update(choices=rel_list, value=kept_bulk),
    )


def on_viewer_timer_tick(
    filter_text: str,
    limit_choice: Any,
    prev_sig: str,
    current_video: str | None,
    current_selected_path: str | None = None,
    direct_delete: bool = False,
    current_bulk_selected: list[str] | None = None,
) -> tuple[Any, ...]:
    """Periodic 5s non-flickering refresh handler for the Live Output Viewer."""
    return refresh_output_viewer(
        filter_text=filter_text,
        limit_choice=limit_choice,
        prev_sig=prev_sig,
        current_video=current_video,
        current_selected_path=current_selected_path,
        direct_delete=direct_delete,
        current_bulk_selected=current_bulk_selected,
        force=False,
    )


def on_viewer_manual_refresh(
    filter_text: str,
    limit_choice: Any,
    prev_sig: str,
    current_video: str | None,
    current_selected_path: str | None = None,
    direct_delete: bool = False,
    current_bulk_selected: list[str] | None = None,
) -> tuple[Any, ...]:
    """Forced refresh handler on load, filter change, limit change, or button click."""
    return refresh_output_viewer(
        filter_text=filter_text,
        limit_choice=limit_choice,
        prev_sig=prev_sig,
        current_video=current_video,
        current_selected_path=current_selected_path,
        direct_delete=direct_delete,
        current_bulk_selected=current_bulk_selected,
        force=True,
    )


def on_toggle_viewer_autorefresh(enabled: bool) -> Any:
    """Enable or pause the Live Output Viewer 5s auto-refresh timer."""
    return gr.Timer(active=bool(enabled))


def on_select_output_image(
    image_paths: list[str] | None,
    direct_delete: bool,
    evt: gr.SelectData,
    output_dir: Path = OUTPUT_DIR,
) -> tuple[Any, Any, str, str, Any, Any, str]:
    """Show the clicked output image in the zoomable viewer and clear any pending delete."""
    paths = list(image_paths or [])
    try:
        idx = int(evt.index)
    except (TypeError, ValueError):
        sel, src, payload, _ = _build_selected_image_view(
            paths, None, direct_delete=direct_delete, output_dir=output_dir
        )
        return sel, src, payload, "*Ungültige Bildauswahl.*", None, gr.update(visible=False), ""
    if idx < 0 or idx >= len(paths):
        sel, src, payload, _ = _build_selected_image_view(
            paths, None, direct_delete=direct_delete, output_dir=output_dir
        )
        return (
            sel,
            src,
            payload,
            "*Datei nicht mehr in der aktuellen Ansicht.*",
            None,
            gr.update(visible=False),
            "",
        )
    sel, src, payload, meta_md = _build_selected_image_view(
        paths, paths[idx], direct_delete=direct_delete, output_dir=output_dir
    )
    return sel, src, payload, meta_md, None, gr.update(visible=False), ""


def on_step_output_image(
    image_paths: list[str] | None,
    current_selected_path: str | None,
    direct_delete: bool,
    delta: int,
    output_dir: Path = OUTPUT_DIR,
) -> tuple[Any, Any, str, str, Any, Any, str]:
    """Step forward or backward through currently shown output images with wrap-around."""
    paths = list(image_paths or [])
    if not paths:
        sel, src, payload, meta_md = _build_selected_image_view(
            paths, None, direct_delete=direct_delete, output_dir=output_dir
        )
        return sel, src, payload, meta_md, None, gr.update(visible=False), ""
    try:
        cur_idx = paths.index(current_selected_path) if current_selected_path else -1
    except ValueError:
        cur_idx = -1
    if cur_idx < 0:
        next_idx = 0 if delta >= 0 else len(paths) - 1
    else:
        next_idx = (cur_idx + int(delta)) % len(paths)
    sel, src, payload, meta_md = _build_selected_image_view(
        paths, paths[next_idx], direct_delete=direct_delete, output_dir=output_dir
    )
    return sel, src, payload, meta_md, None, gr.update(visible=False), ""


def _noop_viewer_10(prev_sig: str = "") -> tuple[Any, ...]:
    return (
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
        prev_sig,
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
    )


def _execute_delete_selected_image(
    target_path: str | None,
    image_paths: list[str] | None,
    filter_text: str,
    limit_choice: Any,
    prev_sig: str,
    current_video: str | None,
    direct_delete: bool,
    current_bulk_selected: list[str] | None,
    output_dir: Path = OUTPUT_DIR,
) -> tuple[Any, ...]:
    """Delete target_path safely and force-refresh the viewer selecting the neighbor image."""
    paths = list(image_paths or [])
    if not target_path:
        return (
            *_noop_viewer_10(prev_sig),
            None,
            gr.update(visible=False),
            "",
        )
    try:
        old_idx = paths.index(target_path)
    except ValueError:
        old_idx = 0

    deleted, errors = delete_output_files(
        [target_path],
        output_dir=output_dir,
        allowed_extensions=OUTPUT_IMAGE_EXTENSIONS,
    )
    if deleted:
        notice = f"**Gelöscht:** `{deleted[0]}`"
    elif errors:
        notice = f"**Fehler:** {errors[0]}"
    else:
        notice = "*Nichts gelöscht.*"

    refreshed = refresh_output_viewer(
        filter_text=filter_text,
        limit_choice=limit_choice,
        prev_sig=prev_sig,
        current_video=current_video,
        current_selected_path=None,
        direct_delete=direct_delete,
        current_bulk_selected=current_bulk_selected,
        force=True,
        output_dir=output_dir,
        notice_prefix=notice,
        fallback_index=old_idx,
    )
    return (*refreshed, None, gr.update(visible=False), "")


def on_request_delete_selected_image(
    current_selected_path: str | None,
    image_paths: list[str] | None,
    filter_text: str,
    limit_choice: Any,
    prev_sig: str,
    current_video: str | None,
    direct_delete: bool,
    current_bulk_selected: list[str] | None,
    output_dir: Path = OUTPUT_DIR,
) -> tuple[Any, ...]:
    """Either delete immediately (direct_delete=True) or show inline confirmation prompt."""
    if not current_selected_path:
        return (
            *_noop_viewer_10(prev_sig),
            None,
            gr.update(visible=False),
            "",
        )
    if direct_delete:
        return _execute_delete_selected_image(
            target_path=current_selected_path,
            image_paths=image_paths,
            filter_text=filter_text,
            limit_choice=limit_choice,
            prev_sig=prev_sig,
            current_video=current_video,
            direct_delete=direct_delete,
            current_bulk_selected=current_bulk_selected,
            output_dir=output_dir,
        )
    resolved = _safe_resolve_output_file(
        current_selected_path,
        output_dir=output_dir,
        allowed_extensions=OUTPUT_IMAGE_EXTENSIONS,
    )
    if resolved is None:
        return (
            *_noop_viewer_10(prev_sig),
            None,
            gr.update(visible=False),
            "",
        )
    rel = _rel_output_label(resolved, output_dir)
    return (
        *_noop_viewer_10(prev_sig),
        str(resolved),
        gr.update(visible=True),
        f"**Endgültig löschen?** `{rel}` — kann nicht rückgängig gemacht werden.",
    )


def on_confirm_delete_selected_image(
    pending_delete_path: str | None,
    image_paths: list[str] | None,
    filter_text: str,
    limit_choice: Any,
    prev_sig: str,
    current_video: str | None,
    direct_delete: bool,
    current_bulk_selected: list[str] | None,
    output_dir: Path = OUTPUT_DIR,
) -> tuple[Any, ...]:
    """Confirm and delete the previously armed output image."""
    return _execute_delete_selected_image(
        target_path=pending_delete_path,
        image_paths=image_paths,
        filter_text=filter_text,
        limit_choice=limit_choice,
        prev_sig=prev_sig,
        current_video=current_video,
        direct_delete=direct_delete,
        current_bulk_selected=current_bulk_selected,
        output_dir=output_dir,
    )


def on_exec_delete_selected_image(
    current_selected_path: str | None,
    image_paths: list[str] | None,
    filter_text: str,
    limit_choice: Any,
    prev_sig: str,
    current_video: str | None,
    direct_delete: bool,
    current_bulk_selected: list[str] | None,
    output_dir: Path = OUTPUT_DIR,
) -> tuple[Any, ...]:
    """Execute immediate delete of current_selected_path (called from JS toolbar after arming)."""
    return _execute_delete_selected_image(
        target_path=current_selected_path,
        image_paths=image_paths,
        filter_text=filter_text,
        limit_choice=limit_choice,
        prev_sig=prev_sig,
        current_video=current_video,
        direct_delete=direct_delete,
        current_bulk_selected=current_bulk_selected,
        output_dir=output_dir,
    )


def on_cancel_delete_selected_image() -> tuple[Any, Any, str]:
    """Cancel pending single-image delete."""
    return None, gr.update(visible=False), ""


def on_bulk_select_all_output_images(
    image_paths: list[str] | None,
    output_dir: Path = OUTPUT_DIR,
) -> tuple[Any, Any, str, str]:
    """Select all currently displayed output images in the bulk-delete checkbox group."""
    rels: list[str] = []
    for raw in image_paths or []:
        p = _safe_resolve_output_file(
            raw, output_dir=output_dir, allowed_extensions=OUTPUT_IMAGE_EXTENSIONS
        )
        if p is not None:
            rels.append(_rel_output_label(p, output_dir))
    return gr.update(value=rels), gr.update(visible=False), "", f"**Ausgewählt:** `{len(rels)}` Bilder."


def on_bulk_clear_output_images() -> tuple[Any, Any, str, str]:
    """Clear bulk-delete selection."""
    return gr.update(value=[]), gr.update(visible=False), "", "*Auswahl geleert.*"


def _execute_bulk_delete_output_images(
    selected_rels: list[str] | None,
    filter_text: str,
    limit_choice: Any,
    prev_sig: str,
    current_video: str | None,
    current_selected_path: str | None,
    direct_delete: bool,
    output_dir: Path = OUTPUT_DIR,
) -> tuple[Any, ...]:
    rels = [r for r in (selected_rels or []) if r]
    if not rels:
        return (*_noop_viewer_10(prev_sig), gr.update(visible=False), "", "*Keine Bilder ausgewählt.*")
    deleted, errors = delete_output_files(
        rels, output_dir=output_dir, allowed_extensions=OUTPUT_IMAGE_EXTENSIONS
    )
    parts: list[str] = []
    if deleted:
        parts.append(f"**{len(deleted)} Bild(er) gelöscht.**")
    if errors:
        parts.append(f"**{len(errors)} Fehler:** {errors[0]}")
    status_msg = " ".join(parts) if parts else "*Nichts gelöscht.*"

    refreshed = refresh_output_viewer(
        filter_text=filter_text,
        limit_choice=limit_choice,
        prev_sig=prev_sig,
        current_video=current_video,
        current_selected_path=current_selected_path,
        direct_delete=direct_delete,
        current_bulk_selected=[],
        force=True,
        output_dir=output_dir,
        notice_prefix=status_msg,
    )
    return (*refreshed, gr.update(visible=False), "", status_msg)


def on_request_bulk_delete_output_images(
    selected_rels: list[str] | None,
    filter_text: str,
    limit_choice: Any,
    prev_sig: str,
    current_video: str | None,
    current_selected_path: str | None,
    direct_delete: bool,
    output_dir: Path = OUTPUT_DIR,
) -> tuple[Any, ...]:
    """Arm confirmation for bulk delete, or delete immediately if direct_delete=True."""
    rels = [r for r in (selected_rels or []) if r]
    if not rels:
        return (*_noop_viewer_10(prev_sig), gr.update(visible=False), "", "*Bitte zuerst Bilder auswählen.*")
    if direct_delete:
        return _execute_bulk_delete_output_images(
            selected_rels=rels,
            filter_text=filter_text,
            limit_choice=limit_choice,
            prev_sig=prev_sig,
            current_video=current_video,
            current_selected_path=current_selected_path,
            direct_delete=direct_delete,
            output_dir=output_dir,
        )
    return (
        *_noop_viewer_10(prev_sig),
        gr.update(visible=True),
        f"**`{len(rels)}` Bild(er) endgültig löschen?** — kann nicht rückgängig gemacht werden.",
        "",
    )


def on_confirm_bulk_delete_output_images(
    selected_rels: list[str] | None,
    filter_text: str,
    limit_choice: Any,
    prev_sig: str,
    current_video: str | None,
    current_selected_path: str | None,
    direct_delete: bool,
    output_dir: Path = OUTPUT_DIR,
) -> tuple[Any, ...]:
    """Confirm and delete all selected images in the bulk-delete checkbox group."""
    return _execute_bulk_delete_output_images(
        selected_rels=selected_rels,
        filter_text=filter_text,
        limit_choice=limit_choice,
        prev_sig=prev_sig,
        current_video=current_video,
        current_selected_path=current_selected_path,
        direct_delete=direct_delete,
        output_dir=output_dir,
    )


def on_cancel_bulk_delete_output_images() -> tuple[Any, str, str]:
    """Cancel pending bulk image deletion."""
    return gr.update(visible=False), "", "*Löschen abgebrochen.*"


def on_select_output_video(
    rel_path: str | None, output_dir: Path = OUTPUT_DIR
) -> str | None:
    """Resolve a selected relative video path safely inside output_dir."""
    resolved = _safe_resolve_output_file(
        rel_path, output_dir=output_dir, allowed_extensions=OUTPUT_VIDEO_EXTENSIONS
    )
    return str(resolved) if resolved is not None else None


def _execute_delete_output_video(
    video_rel: str | None,
    filter_text: str,
    limit_choice: Any,
    output_dir: Path = OUTPUT_DIR,
) -> tuple[Any, Any, Any, Any, Any, str, str]:
    if not video_rel:
        return (
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(visible=False),
            "",
            "*Kein Video ausgewählt.*",
        )
    deleted, errors = delete_output_files(
        [video_rel], output_dir=output_dir, allowed_extensions=OUTPUT_VIDEO_EXTENSIONS
    )
    all_images, all_videos = _scan_output_media(output_dir, filter_text)
    if isinstance(limit_choice, (int, float)) or (
        isinstance(limit_choice, str) and limit_choice.isdigit()
    ):
        shown_images = all_images[: max(1, int(limit_choice))]
    else:
        shown_images = all_images
    sig = _compute_viewer_signature(shown_images, all_videos, filter_text, limit_choice)
    video_choices = [rel for _, rel, _, _ in all_videos]
    next_vid = video_choices[0] if video_choices else None
    next_vid_path = on_select_output_video(next_vid, output_dir=output_dir) if next_vid else None
    now_str = time.strftime("%H:%M:%S")
    info_md = (
        f"**Ordner:** `{output_dir}` | **Bilder:** `{len(all_images)}` "
        f"(angezeigt: `{len(shown_images)}`) | **Videos:** `{len(all_videos)}` | "
        f"**Stand:** `{now_str}`"
    )
    status_msg = (
        f"**Video gelöscht:** `{deleted[0]}`"
        if deleted
        else (f"**Fehler:** {errors[0]}" if errors else "*Nichts gelöscht.*")
    )
    return (
        gr.Dropdown(choices=video_choices, value=next_vid),
        next_vid_path,
        info_md,
        sig,
        gr.update(visible=False),
        "",
        status_msg,
    )


def on_request_delete_output_video(
    video_rel: str | None,
    filter_text: str = "",
    limit_choice: Any = 50,
    direct_delete: bool = False,
    output_dir: Path = OUTPUT_DIR,
) -> tuple[Any, Any, Any, Any, Any, str, str]:
    """Arm confirmation for deleting the selected video, or delete immediately if direct_delete=True."""
    if not video_rel:
        return (
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(visible=False),
            "",
            "*Kein Video ausgewählt.*",
        )
    if direct_delete:
        return _execute_delete_output_video(video_rel, filter_text, limit_choice, output_dir=output_dir)
    resolved = _safe_resolve_output_file(
        video_rel, output_dir=output_dir, allowed_extensions=OUTPUT_VIDEO_EXTENSIONS
    )
    if resolved is None:
        return (
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(visible=False),
            "",
            f"*Ungültige Videodatei:* `{video_rel}`",
        )
    rel = _rel_output_label(resolved, output_dir)
    return (
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(visible=True),
        f"**Video endgültig löschen?** `{rel}` — kann nicht rückgängig gemacht werden.",
        "",
    )


def on_confirm_delete_output_video(
    video_rel: str | None,
    filter_text: str = "",
    limit_choice: Any = 50,
    output_dir: Path = OUTPUT_DIR,
) -> tuple[Any, Any, Any, Any, Any, str, str]:
    """Confirm and delete the selected video file."""
    return _execute_delete_output_video(video_rel, filter_text, limit_choice, output_dir=output_dir)


def on_cancel_delete_output_video() -> tuple[Any, str, str]:
    """Cancel pending video deletion."""
    return gr.update(visible=False), "", "*Löschen abgebrochen.*"


def build_viewer_zip(
    image_paths: list[str] | None, output_dir: Path = OUTPUT_DIR
) -> tuple[Any, str]:
    """Package currently displayed output images into a downloadable ZIP without re-encoding."""
    paths = list(image_paths or [])
    if not paths:
        return gr.update(value=None, visible=False), "*Keine Bilder zum Packen vorhanden.*"

    try:
        base_resolved = output_dir.resolve()
    except OSError:
        return gr.update(value=None, visible=False), "*Output-Ordner nicht erreichbar.*"

    valid_files: list[tuple[Path, str]] = []
    for raw in paths:
        try:
            p = Path(raw).resolve()
            if p.is_file() and p.is_relative_to(base_resolved):
                valid_files.append((p, p.relative_to(base_resolved).as_posix()))
        except OSError:
            continue

    if not valid_files:
        return gr.update(value=None, visible=False), "*Keine gültigen Bilder gefunden.*"

    GRADIO_TEMP_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = GRADIO_TEMP_DIR / f"output_viewer_{uuid.uuid4().hex[:8]}.zip"
    tmp_path = zip_path.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for abs_p, arc_name in valid_files:
            zf.write(abs_p, arcname=arc_name)
    tmp_path.replace(zip_path)

    return (
        gr.update(value=str(zip_path), visible=True),
        f"**ZIP bereit:** `{len(valid_files)}` Bilder gepackt (`{zip_path.name}`).",
    )


def _launch_accepts_css() -> bool:
    """Return True if gr.Blocks.launch accepts css= (Gradio 6+), else False (Gradio 5)."""
    try:
        return "css" in inspect.signature(gr.Blocks.launch).parameters
    except (TypeError, ValueError):
        return False


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via a temporary .part file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".part")
    data = json.dumps(payload, ensure_ascii=False, indent=2)
    tmp_path.write_text(data, encoding="utf-8")
    os.replace(tmp_path, path)


def _atomic_save_pil(image: Image.Image, path: Path, fmt: str = "PNG") -> None:
    """Save a PIL image atomically via a temporary .part file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".part")
    img_to_save = image.convert("RGB") if fmt.upper() == "JPEG" else image
    img_to_save.save(tmp_path, format=fmt)
    os.replace(tmp_path, path)


def _atomic_copy_file(src: Path, dst: Path) -> None:
    """Copy a file atomically via a temporary .part file and os.replace."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.with_name(dst.name + ".part")
    shutil.copy2(src, tmp_path)
    os.replace(tmp_path, dst)


def _cleanup_glob(
    directory: Path, pattern: str, keep: set[str] | None = None
) -> None:
    """Remove obsolete files matching pattern inside directory while preserving paths in keep."""
    if not directory.is_dir():
        return
    keep_resolved: set[str] = set()
    for item in keep or ():
        try:
            keep_resolved.add(str(Path(item).resolve()))
        except OSError:
            keep_resolved.add(str(item))
    for candidate in directory.glob(pattern):
        try:
            cand_key = str(candidate.resolve())
        except OSError:
            cand_key = str(candidate)
        if cand_key in keep_resolved:
            continue
        try:
            if candidate.is_file() or candidate.is_symlink():
                candidate.unlink(missing_ok=True)
            elif candidate.is_dir():
                shutil.rmtree(candidate, ignore_errors=True)
        except OSError:
            pass


def _extract_progress_state(progress_html: str) -> str:
    """Extract semantic state ('idle'/'running'/'done'/'cancelled'/'error') from progress HTML."""
    match = re.search(r'data-state="([a-z]+)"', progress_html or "")
    if match:
        return match.group(1)
    if "#3b82f6" in (progress_html or ""):
        return "running"
    return "idle"


def _normalize_h3_variant(value: Any) -> str:
    """Map current and legacy MiniMax H3 variant labels to the current constants."""
    text = str(value or "").strip()
    if text == H3_VARIANT_QUALITY:
        return H3_VARIANT_QUALITY
    if text == H3_VARIANT_TURBO:
        return H3_VARIANT_TURBO
    low = text.lower()
    if "qualität" in low or "quality" in low or "raw" in low or "20 step" in low:
        return H3_VARIANT_QUALITY
    return H3_VARIANT_TURBO


def _is_gr_update(val: Any) -> bool:
    """Return True if val is a Gradio update dict."""
    return isinstance(val, dict) and val.get("__type__") == "update"


def _gr_update_has_value(val: Any) -> bool:
    """Return True if val is a Gradio update dict carrying an explicit 'value'."""
    return _is_gr_update(val) and "value" in val


def _extract_update_value(item: Any) -> tuple[bool, Any]:
    """Extract a JSON-serializable value from gr.update(), a plain value, or a Gradio component."""
    if _is_gr_update(item):
        return ("value" in item, item.get("value"))
    if isinstance(item, (str, int, float, bool, list, tuple, dict, type(None))):
        return (True, item)
    if hasattr(item, "value"):
        return (True, getattr(item, "value"))
    return (False, None)


def _gr_update_visible(val: Any) -> bool | None:
    """Return explicit 'visible' flag from a Gradio update dict, or None."""
    if _is_gr_update(val) and "visible" in val:
        return bool(val["visible"])
    return None


def _noop_progress(*_args: Any, **_kwargs: Any) -> None:
    """No-op progress callback used inside background worker threads."""
    return None


def _safe_filename(name: str) -> str:
    """Sanitize an uploaded filename to a safe basename."""
    base = Path(str(name or "file")).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return cleaned or "file"


def _pil_from_any(value: Any) -> Image.Image | None:
    """Convert a PIL image or image file path into an RGB PIL copy, or None."""
    if value is None:
        return None
    if isinstance(value, Image.Image):
        return value.copy()
    if isinstance(value, (str, Path)):
        p = Path(value)
        if p.is_file():
            try:
                with Image.open(p) as im:
                    return im.convert("RGB").copy()
            except OSError:
                return None
    return None


def _default_idle_progress_html() -> str:
    """Render the default idle progress card."""
    return render_progress_html(
        "Bereit",
        "Wähle ein Modell und starte eine Generierung.",
        percent=0.0,
        state="idle",
    )


class SingleSessionStore:
    """Thread-safe server-side singleton state store persisted atomically to UI_STATE_DIR."""

    def __init__(self, state_dir: Path = UI_STATE_DIR) -> None:
        self.state_dir = Path(state_dir)
        self.inputs_dir = self.state_dir / "inputs"
        self.bulk_dir = self.inputs_dir / "bulk"
        self.results_dir = self.state_dir / "results"
        self.state_file = self.state_dir / "state.json"
        self._lock = threading.RLock()
        self._state = self._load_from_disk()

    def _default_state(self) -> dict[str, Any]:
        unets = scan_qwen_unets()
        loras = scan_qwen_loras()
        default_lora = QWEN_DEFAULT_LORA if QWEN_DEFAULT_LORA in loras else "None"
        return {
            "version": 1,
            "settings": {
                "model_select": MODEL_QWEN,
                "qwen_mode": QWEN_MODE_STANDARD,
                "qwen_mask_prompt": QWEN_DEFAULT_MASK_PROMPT,
                "qwen_mask_index": "",
                "qwen_mask_blur": QWEN_DEFAULT_MASK_BLUR,
                "qwen_mask_grow": QWEN_DEFAULT_MASK_GROW,
                "qwen_prompt": "",
                "qwen_unet": unets[0] if unets else QWEN_UNET_BF16,
                "qwen_realism": True,
                "qwen_turbo": False,
                "qwen_denoise": QWEN_DEFAULT_DENOISE,
                "qwen_num_generations": 1,
                "qwen_lora_1": default_lora,
                "qwen_strength_1": 0.80,
                "qwen_lora_2": "None",
                "qwen_strength_2": 1.0,
                "qwen_steps": QWEN_DEFAULT_STEPS,
                "qwen_cfg": QWEN_DEFAULT_CFG,
                "qwen_seed": -1,
                "qwen_sampler": QWEN_DEFAULT_SAMPLER,
                "qwen_scheduler": QWEN_DEFAULT_SCHEDULER,
                "qwen_cfg_norm": QWEN_DEFAULT_CFG_NORM,
                "qwen_neg_prompt": QWEN_REALISM_NEG_DEFAULT,
                "qwen_resolution": QWEN_DEFAULT_RESOLUTION,
                "qwen_cache_dtype": "default",
                "h3_variant": H3_VARIANT_TURBO,
                "h3_audio_enabled": True,
                "h3_two_pass": True,
                "h3_cond_mode": H3_COND_MODE_AUTO,
                "h3_pass2_steps": H3_TURBO_PASS2_STEPS,
                "h3_pass2_denoise": H3_DEFAULT_PASS2_DENOISE,
                "h3_ref_image_size": "max",
                "h3_face_fix": H3_DEFAULT_FACE_FIX,
                "h3_face_restore": H3_DEFAULT_FACE_RESTORE,
                "h3_face_thresh": H3_DEFAULT_FACE_THRESH,
                "h3_prompt": "",
                "h3_audio_prompt": "",
                "h3_duration": 5.0,
                "h3_resolution": H3_RES_720P,
                "h3_aspect": H3_ASPECT_AUTO,
                "h3_seed": -1,
                "h3_steps": H3_TURBO_STEPS,
                "h3_sampler": H3_TURBO_SAMPLER,
                "h3_scheduler": H3_TURBO_SCHEDULER,
                "h3_cfg": H3_DEFAULT_CFG,
                "h3_neg_prompt": "",
                "viewer_filter": "",
                "viewer_limit": 50,
                "viewer_autorefresh": True,
            },
            "inputs": {
                "qwen_image_path": None,
                "qwen_bulk_paths": [],
                "qwen_ref_image_path": None,
                "qwen_mask_override_path": None,
                "qwen_mask_painted_path": None,
                "h3_image_path": None,
                "h3_last_image_path": None,
                "h3_ref_image_path": None,
            },
            "outputs": {
                "latest_qwen_image_path": None,
                "qwen_gallery": [],
                "qwen_mask_preview_path": None,
                "qwen_bulk_zip_path": None,
                "h3_video_path": None,
                "progress_html": _default_idle_progress_html(),
                "progress_state": "idle",
                "status_text": "",
            },
        }

    def _validate_and_clean(self, raw: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        defaults = self._default_state()
        dirty = False
        state = copy.deepcopy(defaults)

        raw_settings = raw.get("settings")
        if isinstance(raw_settings, dict):
            for key, default_val in defaults["settings"].items():
                if key in raw_settings:
                    state["settings"][key] = raw_settings[key]

        s = state["settings"]
        unets = scan_qwen_unets()
        loras = scan_qwen_loras()
        default_lora = QWEN_DEFAULT_LORA if QWEN_DEFAULT_LORA in loras else "None"

        if s["model_select"] not in (MODEL_QWEN, MODEL_H3):
            s["model_select"] = MODEL_QWEN
            dirty = True
        if s["qwen_mode"] not in QWEN_MODE_CHOICES:
            s["qwen_mode"] = QWEN_MODE_STANDARD
            dirty = True
        if s["qwen_unet"] not in unets:
            s["qwen_unet"] = unets[0] if unets else QWEN_UNET_BF16
            dirty = True
        if s["qwen_lora_1"] not in loras:
            s["qwen_lora_1"] = default_lora
            dirty = True
        if s["qwen_lora_2"] not in loras:
            s["qwen_lora_2"] = "None"
            dirty = True
        if s["qwen_sampler"] not in QWEN_SAMPLER_CHOICES:
            s["qwen_sampler"] = QWEN_DEFAULT_SAMPLER
            dirty = True
        if s["qwen_scheduler"] not in QWEN_SCHEDULER_CHOICES:
            s["qwen_scheduler"] = QWEN_DEFAULT_SCHEDULER
            dirty = True
        if s["qwen_resolution"] not in (0, 1024, 1280, 1536, 2048):
            try:
                res_int = int(s["qwen_resolution"])
            except (TypeError, ValueError):
                res_int = QWEN_DEFAULT_RESOLUTION
            s["qwen_resolution"] = (
                res_int if res_int in (0, 1024, 1280, 1536, 2048) else QWEN_DEFAULT_RESOLUTION
            )
            dirty = True
        if s["qwen_cache_dtype"] not in ("default", "int8", "int4"):
            s["qwen_cache_dtype"] = "default"
            dirty = True

        norm_h3_variant = _normalize_h3_variant(s["h3_variant"])
        if norm_h3_variant != s["h3_variant"]:
            s["h3_variant"] = norm_h3_variant
            dirty = True
        norm_h3_res = _normalize_h3_resolution(s["h3_resolution"])
        if norm_h3_res != s["h3_resolution"]:
            s["h3_resolution"] = norm_h3_res
            dirty = True
        norm_h3_cond = _normalize_h3_cond_mode(s["h3_cond_mode"])
        if norm_h3_cond != s["h3_cond_mode"]:
            s["h3_cond_mode"] = norm_h3_cond
            dirty = True
        if s["h3_ref_image_size"] not in H3_REF_SIZE_CHOICES:
            s["h3_ref_image_size"] = "max"
            dirty = True
        if s["h3_aspect"] not in H3_ASPECT_CHOICES:
            s["h3_aspect"] = H3_ASPECT_AUTO
            dirty = True
        if s["viewer_limit"] not in VIEWER_LIMIT_CHOICES:
            try:
                lim_int = int(s["viewer_limit"])
            except (TypeError, ValueError):
                lim_int = 50
            s["viewer_limit"] = lim_int if lim_int in VIEWER_LIMIT_CHOICES else 50
            dirty = True

        s["qwen_realism"] = bool(s["qwen_realism"])
        s["qwen_turbo"] = bool(s["qwen_turbo"])
        s["h3_audio_enabled"] = bool(s["h3_audio_enabled"])
        s["h3_two_pass"] = bool(s["h3_two_pass"])
        s["h3_face_fix"] = bool(s["h3_face_fix"])
        try:
            s["h3_face_restore"] = max(0.0, min(1.0, float(s["h3_face_restore"])))
        except (TypeError, ValueError):
            s["h3_face_restore"] = H3_DEFAULT_FACE_RESTORE
            dirty = True
        try:
            s["h3_face_thresh"] = max(0.10, min(0.50, float(s["h3_face_thresh"])))
        except (TypeError, ValueError):
            s["h3_face_thresh"] = H3_DEFAULT_FACE_THRESH
            dirty = True
        s["viewer_autorefresh"] = bool(s["viewer_autorefresh"])

        raw_inputs = raw.get("inputs")
        if isinstance(raw_inputs, dict):
            for key in (
                "qwen_image_path",
                "qwen_ref_image_path",
                "qwen_mask_override_path",
                "qwen_mask_painted_path",
                "h3_image_path",
                "h3_last_image_path",
                "h3_ref_image_path",
            ):
                val = raw_inputs.get(key)
                if val and isinstance(val, str) and Path(val).is_file():
                    state["inputs"][key] = val
                elif val is not None:
                    state["inputs"][key] = None
                    dirty = True
            bulk_raw = raw_inputs.get("qwen_bulk_paths")
            if isinstance(bulk_raw, list):
                valid_bulk = [
                    p for p in bulk_raw if isinstance(p, str) and Path(p).is_file()
                ]
                if len(valid_bulk) != len(bulk_raw):
                    dirty = True
                state["inputs"]["qwen_bulk_paths"] = valid_bulk

        raw_outputs = raw.get("outputs")
        if isinstance(raw_outputs, dict):
            for key in (
                "latest_qwen_image_path",
                "qwen_mask_preview_path",
                "qwen_bulk_zip_path",
                "h3_video_path",
            ):
                val = raw_outputs.get(key)
                if val and isinstance(val, str) and Path(val).is_file():
                    state["outputs"][key] = val
                elif val is not None:
                    state["outputs"][key] = None
                    dirty = True
            gal_raw = raw_outputs.get("qwen_gallery")
            if isinstance(gal_raw, list):
                valid_gal: list[list[str]] = []
                for entry in gal_raw:
                    if (
                        isinstance(entry, (list, tuple))
                        and len(entry) >= 1
                        and isinstance(entry[0], str)
                        and Path(entry[0]).is_file()
                    ):
                        cap = str(entry[1]) if len(entry) >= 2 else ""
                        valid_gal.append([entry[0], cap])
                    else:
                        dirty = True
                state["outputs"]["qwen_gallery"] = valid_gal
            if isinstance(raw_outputs.get("status_text"), str):
                state["outputs"]["status_text"] = raw_outputs["status_text"]
            prog_html = raw_outputs.get("progress_html")
            prog_state = raw_outputs.get("progress_state")
            if isinstance(prog_html, str) and prog_html.strip():
                detected = _extract_progress_state(prog_html)
                if prog_state == "running" or detected == "running":
                    state["outputs"]["progress_html"] = render_progress_html(
                        "Bereit",
                        "Vorheriger Server-Lauf wurde beendet – Einstellungen & Ergebnisse wurden wiederhergestellt.",
                        percent=0.0,
                        state="idle",
                    )
                    state["outputs"]["progress_state"] = "idle"
                    if not state["outputs"]["status_text"]:
                        state["outputs"]["status_text"] = (
                            "Server neu gestartet – vorheriger Job war nicht mehr aktiv."
                        )
                    dirty = True
                else:
                    state["outputs"]["progress_html"] = prog_html
                    state["outputs"]["progress_state"] = (
                        prog_state if isinstance(prog_state, str) else detected
                    )

        return state, dirty

    def _load_from_disk(self) -> dict[str, Any]:
        if not self.state_file.is_file():
            return self._default_state()
        try:
            raw = json.loads(self.state_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            return self._default_state()
        if not isinstance(raw, dict):
            return self._default_state()
        cleaned, dirty = self._validate_and_clean(raw)
        if dirty:
            try:
                _atomic_write_json(self.state_file, cleaned)
            except OSError:
                pass
        return cleaned

    def _persist_unlocked(self) -> None:
        _atomic_write_json(self.state_file, self._state)

    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._state)

    def update_settings(self, **kwargs: Any) -> None:
        with self._lock:
            changed = False
            settings = self._state["settings"]
            for key, value in kwargs.items():
                if key not in settings:
                    continue
                if key == "h3_variant":
                    value = _normalize_h3_variant(value)
                elif key == "h3_resolution":
                    value = _normalize_h3_resolution(value)
                elif key == "h3_cond_mode":
                    value = _normalize_h3_cond_mode(value)
                elif key == "h3_ref_image_size":
                    value = value if value in H3_REF_SIZE_CHOICES else "max"
                elif key == "h3_face_restore":
                    try:
                        value = max(0.0, min(1.0, float(value)))
                    except (TypeError, ValueError):
                        value = H3_DEFAULT_FACE_RESTORE
                elif key == "h3_face_thresh":
                    try:
                        value = max(0.10, min(0.50, float(value)))
                    except (TypeError, ValueError):
                        value = H3_DEFAULT_FACE_THRESH
                elif key == "qwen_resolution":
                    try:
                        value = int(value) if value is not None else QWEN_DEFAULT_RESOLUTION
                    except (TypeError, ValueError):
                        value = QWEN_DEFAULT_RESOLUTION
                elif key == "viewer_limit":
                    if value != "Alle":
                        try:
                            value = int(value)
                        except (TypeError, ValueError):
                            value = 50
                elif key in (
                    "qwen_realism",
                    "qwen_turbo",
                    "h3_audio_enabled",
                    "h3_two_pass",
                    "h3_face_fix",
                    "viewer_autorefresh",
                ):
                    value = bool(value)
                if settings[key] != value:
                    settings[key] = value
                    changed = True
            if changed:
                self._persist_unlocked()

    def update_outputs(self, persist: bool = True, **kwargs: Any) -> None:
        with self._lock:
            changed = False
            outputs = self._state["outputs"]
            for key, value in kwargs.items():
                if key not in outputs:
                    continue
                if outputs[key] != value:
                    outputs[key] = value
                    changed = True
            if "progress_html" in kwargs and "progress_state" not in kwargs:
                new_ps = _extract_progress_state(str(kwargs["progress_html"] or ""))
                if outputs["progress_state"] != new_ps:
                    outputs["progress_state"] = new_ps
                    changed = True
            if persist and changed:
                self._persist_unlocked()

    def save_input_image(self, slot: str, image: Image.Image | None) -> str | None:
        """Persist an input PIL image under inputs/{slot}_{uid8}.png, or clear slot if None."""
        state_key = slot if slot.endswith("_path") else f"{slot}_path"
        prefix = state_key[:-5]
        with self._lock:
            if image is None:
                self._state["inputs"][state_key] = None
                _cleanup_glob(self.inputs_dir, f"{prefix}_*.png")
                self._persist_unlocked()
                return None
            self.inputs_dir.mkdir(parents=True, exist_ok=True)
            mode = "L" if prefix == "qwen_mask_override" else "RGB"
            img_conv = image.convert(mode)
            target = self.inputs_dir / f"{prefix}_{uuid.uuid4().hex[:8]}.png"
            _atomic_save_pil(img_conv, target, fmt="PNG")
            _cleanup_glob(self.inputs_dir, f"{prefix}_*.png", keep={str(target)})
            self._state["inputs"][state_key] = str(target)
            self._persist_unlocked()
            return str(target)

    def save_painted_mask_data_url(self, data_url: str | None) -> str | None:
        """Decode and persist the canvas mask data URL, or remove it if empty."""
        with self._lock:
            if not data_url or not str(data_url).strip():
                self._state["inputs"]["qwen_mask_painted_path"] = None
                _cleanup_glob(self.inputs_dir, "qwen_mask_painted_*.png")
                self._persist_unlocked()
                return None
            mask_img = decode_mask_data_url(data_url)
            if mask_img is None or mask_img.getbbox() is None:
                self._state["inputs"]["qwen_mask_painted_path"] = None
                _cleanup_glob(self.inputs_dir, "qwen_mask_painted_*.png")
                self._persist_unlocked()
                return None
            self.inputs_dir.mkdir(parents=True, exist_ok=True)
            target = self.inputs_dir / f"qwen_mask_painted_{uuid.uuid4().hex[:8]}.png"
            _atomic_save_pil(mask_img.convert("L"), target, fmt="PNG")
            _cleanup_glob(self.inputs_dir, "qwen_mask_painted_*.png", keep={str(target)})
            self._state["inputs"]["qwen_mask_painted_path"] = str(target)
            self._persist_unlocked()
            return str(target)

    def get_painted_mask_data_url(self) -> str:
        """Return persisted painted mask as a PNG data URL for canvas restore, or ''."""
        with self._lock:
            mask_path = self._state["inputs"].get("qwen_mask_painted_path")
        if not mask_path or not Path(mask_path).is_file():
            return ""
        try:
            with Image.open(mask_path) as im:
                buf = BytesIO()
                im.convert("L").save(buf, format="PNG")
            encoded = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/png;base64,{encoded}"
        except OSError:
            return ""

    def get_mask_editor_bg_data_url(self) -> str:
        """Return downscaled JPEG data URL of the persisted Qwen primary image, or ''."""
        with self._lock:
            img_path = self._state["inputs"].get("qwen_image_path")
        if not img_path or not Path(img_path).is_file():
            return ""
        try:
            with Image.open(img_path) as im:
                preview = make_editor_preview(im)
            return image_to_data_url(preview)
        except OSError:
            return ""

    def save_bulk_files(self, bulk_files: Any) -> list[str]:
        """Copy uploaded bulk images atomically into inputs/bulk/{uid8}/ and update state."""
        resolved = _resolve_qwen_bulk_files(bulk_files)
        with self._lock:
            if not resolved:
                self._state["inputs"]["qwen_bulk_paths"] = []
                _cleanup_glob(self.bulk_dir, "*")
                self._persist_unlocked()
                return []
            existing_paths = list(self._state["inputs"].get("qwen_bulk_paths") or [])
            try:
                resolved_norm = [str(p.resolve()) for _, p in resolved]
                existing_norm = [str(Path(p).resolve()) for p in existing_paths]
            except OSError:
                resolved_norm = []
                existing_norm = []
            if resolved_norm and resolved_norm == existing_norm:
                return existing_paths
            batch_dir = self.bulk_dir / uuid.uuid4().hex[:8]
            batch_dir.mkdir(parents=True, exist_ok=True)
            saved_paths: list[str] = []
            for idx, (orig_name, src_path) in enumerate(resolved):
                dst_path = batch_dir / f"{idx + 1:03d}_{_safe_filename(orig_name)}"
                _atomic_copy_file(src_path, dst_path)
                saved_paths.append(str(dst_path))
            _cleanup_glob(self.bulk_dir, "*", keep={str(batch_dir)})
            self._state["inputs"]["qwen_bulk_paths"] = saved_paths
            self._persist_unlocked()
            return list(saved_paths)

    def clear_bulk_files(self) -> None:
        with self._lock:
            self._state["inputs"]["qwen_bulk_paths"] = []
            _cleanup_glob(self.bulk_dir, "*")
            self._persist_unlocked()

    def save_result_image(
        self,
        target_name: str,
        image: Image.Image,
        cleanup_pattern: str | None = None,
        keep: set[str] | None = None,
    ) -> str:
        """Save a generated PIL image atomically under results/."""
        with self._lock:
            self.results_dir.mkdir(parents=True, exist_ok=True)
            dst = self.results_dir / target_name
            _atomic_save_pil(image.convert("RGB"), dst, fmt="PNG")
            if cleanup_pattern:
                keep_set = set(keep or ())
                keep_set.add(str(dst))
                _cleanup_glob(self.results_dir, cleanup_pattern, keep=keep_set)
            return str(dst)

    def save_result_file(
        self,
        target_name: str,
        src_path: Path,
        cleanup_pattern: str | None = None,
    ) -> str:
        """Copy a generated binary file (ZIP/MP4) atomically under results/."""
        with self._lock:
            self.results_dir.mkdir(parents=True, exist_ok=True)
            dst = self.results_dir / target_name
            _atomic_copy_file(src_path, dst)
            if cleanup_pattern:
                _cleanup_glob(self.results_dir, cleanup_pattern, keep={str(dst)})
            return str(dst)

    def reset_inputs_and_settings(self) -> dict[str, Any]:
        """Reset settings and uploaded inputs to defaults without touching OUTPUT_DIR."""
        with self._lock:
            fresh = self._default_state()
            self._state["settings"] = fresh["settings"]
            self._state["inputs"] = fresh["inputs"]
            self._state["outputs"]["progress_html"] = _default_idle_progress_html()
            self._state["outputs"]["progress_state"] = "idle"
            self._state["outputs"]["status_text"] = (
                "Eingaben & Einstellungen auf Standard zurückgesetzt (/workspace/output blieb unverändert)."
            )
            _cleanup_glob(self.inputs_dir, "*")
            self._persist_unlocked()
            return copy.deepcopy(self._state)


class SingleSessionJobManager:
    """Decoupled server-side background job manager shared across all connected devices."""

    SESSION_KEY = "single_session"

    def __init__(self, store: SingleSessionStore) -> None:
        self.store = store
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._running = False
        self._job_label = ""
        self._status_rev = 0
        self._media_rev = 0
        self._enhance_rev = 0
        self._cancel_event = _get_cancel_event(self.SESSION_KEY)
        snap = store.get_snapshot()
        self._progress_html: str = snap["outputs"]["progress_html"]
        self._status_text: str = snap["outputs"]["status_text"]

    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def active_job_label(self) -> str:
        with self._lock:
            return self._job_label

    def get_revs(self) -> tuple[int, int, int]:
        with self._lock:
            return self._status_rev, self._media_rev, self._enhance_rev

    def get_live_state(self) -> dict[str, Any]:
        snap = self.store.get_snapshot()
        with self._lock:
            return {
                "status_rev": self._status_rev,
                "media_rev": self._media_rev,
                "enhance_rev": self._enhance_rev,
                "running": self._running,
                "job_label": self._job_label,
                "progress_html": self._progress_html,
                "status_text": self._status_text,
                "outputs": snap["outputs"],
                "h3_prompt": snap["settings"]["h3_prompt"],
                "h3_audio_prompt": snap["settings"]["h3_audio_prompt"],
            }

    def set_status(
        self,
        status_text: str,
        progress_html: str | None = None,
        persist: bool = True,
    ) -> None:
        with self._lock:
            self._status_text = status_text
            if progress_html is not None:
                self._progress_html = progress_html
            self._status_rev += 1
            cur_html = self._progress_html
        if persist:
            upd: dict[str, Any] = {"status_text": status_text}
            if progress_html is not None:
                upd["progress_html"] = cur_html
            self.store.update_outputs(persist=True, **upd)

    def note_media_changed(self) -> None:
        with self._lock:
            self._media_rev += 1

    def request_cancel(self, comfyui_url: str = COMFYUI_URL) -> str:
        self._cancel_event.set()
        with _CANCEL_LOCK:
            for ev in _CANCEL_EVENTS.values():
                ev.set()
        ok, msg = interrupt_comfyui(comfyui_url)
        if ok:
            status = "Sofort-Abbruch an ComfyUI gesendet (/interrupt + Queue geleert) – laufender Step wird umgehend unterbrochen..."
        else:
            status = f"Abbruch-Signal lokal gesetzt, aber ComfyUI /interrupt fehlgeschlagen ({msg})."
        self.set_status(status, persist=True)
        return status

    def wait_for_idle(self, timeout: float = 5.0) -> bool:
        """Wait for the active background thread to terminate (useful in tests)."""
        with self._lock:
            t = self._thread
        if t is None:
            return True
        t.join(timeout=timeout)
        return not t.is_alive()

    def _begin_job(self, label: str, initial_detail: str) -> str | None:
        """Atomically reserve the single worker slot, or return None if busy."""
        with self._lock:
            if self._running:
                return None
            self._running = True
            self._job_label = label
            self._cancel_event = _get_cancel_event(self.SESSION_KEY)
            self._cancel_event.clear()
            with _CANCEL_LOCK:
                for ev in _CANCEL_EVENTS.values():
                    ev.clear()
            job_id = uuid.uuid4().hex[:8]
            self._progress_html = render_progress_html(
                label,
                detail=initial_detail,
                percent=2.0,
                elapsed_s=0.0,
                state="running",
            )
            self._status_text = f"Starte {label}..."
            self._status_rev += 1
            cur_html = self._progress_html
            cur_status = self._status_text
        self.store.update_outputs(
            persist=True,
            progress_html=cur_html,
            progress_state="running",
            status_text=cur_status,
        )
        return job_id

    def _finish_job(self, job_id: str, final_err: Exception | None = None) -> None:
        del job_id
        with self._lock:
            if final_err is not None:
                self._progress_html = render_progress_html(
                    self._job_label or "Job",
                    detail="Hintergrund-Ausführung fehlgeschlagen",
                    percent=0.0,
                    state="error",
                )
                self._status_text = f"FEHLER ({self._job_label}):\n{final_err}"
                self._status_rev += 1
            final_html = self._progress_html
            final_status = self._status_text
            self._running = False
            self._job_label = ""
            self._thread = None
        self.store.update_outputs(
            persist=True,
            progress_html=final_html,
            progress_state=_extract_progress_state(final_html),
            status_text=final_status,
        )

    def _busy_response(self) -> tuple[str, str]:
        with self._lock:
            msg = (
                f"Es läuft bereits ein Job ({self._job_label or 'aktiv'}) – "
                "bitte warten oder zuerst „■ Abbrechen“ klicken."
            )
            return self._progress_html, msg

    def start_qwen_edit(
        self,
        unet_name: str,
        realism_boost: bool,
        inpaint_mode: str,
        primary_image: Any,
        bulk_files: Any,
        painted_mask_data: str | None,
        mask_override: Any,
        mask_prompt: str,
        mask_index: str,
        mask_blur: int | float,
        mask_grow: int | float,
        ref_image: Any,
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
        denoise: float,
        seed_input: int | float,
        num_generations: int | float,
        resolution: int | float,
        cache_dtype: str,
    ) -> tuple[str, str]:
        """Start run_qwen_edit in a background thread decoupled from browser connections."""
        job_id = self._begin_job("Qwen-Image-2.1 (Bild-Edit / T2I)", "Job wird gestartet...")
        if job_id is None:
            return self._busy_response()

        self.store.update_settings(
            qwen_unet=unet_name,
            qwen_realism=realism_boost,
            qwen_mode=inpaint_mode,
            qwen_mask_prompt=mask_prompt or "",
            qwen_mask_index=mask_index or "",
            qwen_mask_blur=mask_blur,
            qwen_mask_grow=mask_grow,
            qwen_prompt=prompt_text or "",
            qwen_neg_prompt=negative_prompt or "",
            qwen_lora_1=lora_1,
            qwen_strength_1=strength_1,
            qwen_lora_2=lora_2,
            qwen_strength_2=strength_2,
            qwen_steps=steps,
            qwen_cfg=cfg,
            qwen_sampler=sampler_name,
            qwen_scheduler=scheduler,
            qwen_cfg_norm=cfg_norm_strength,
            qwen_denoise=denoise,
            qwen_seed=seed_input,
            qwen_num_generations=num_generations,
            qwen_resolution=resolution,
            qwen_cache_dtype=cache_dtype,
        )

        img_copy = _pil_from_any(primary_image)
        ref_copy = _pil_from_any(ref_image)
        mask_ov_copy = _pil_from_any(mask_override)
        if mask_ov_copy is not None:
            mask_ov_copy = mask_ov_copy.convert("L")
        if inpaint_mode == QWEN_MODE_INPAINT_MANUAL and painted_mask_data:
            self.store.save_painted_mask_data_url(painted_mask_data)
        mask_data_copy = painted_mask_data or self.store.get_painted_mask_data_url()

        bulk_paths: list[str] = []
        resolved_bulk = _resolve_qwen_bulk_files(bulk_files)
        if resolved_bulk:
            bulk_paths = self.store.save_bulk_files(bulk_files)
        else:
            bulk_paths = list(self.store.get_snapshot()["inputs"].get("qwen_bulk_paths") or [])

        def _worker() -> None:
            saved_gallery: list[list[str]] = []
            saved_gallery_keep: set[str] = set()
            latest_seq = 0
            mask_seq = 0
            err: Exception | None = None
            try:
                gen = run_qwen_edit(
                    unet_name=unet_name,
                    realism_boost=realism_boost,
                    inpaint_mode=inpaint_mode,
                    primary_image=img_copy,
                    bulk_files=bulk_paths,
                    painted_mask_data=mask_data_copy,
                    mask_override=mask_ov_copy,
                    mask_prompt=mask_prompt,
                    mask_index=mask_index,
                    mask_blur=mask_blur,
                    mask_grow=mask_grow,
                    ref_image=ref_copy,
                    prompt_text=prompt_text,
                    negative_prompt=negative_prompt,
                    lora_1=lora_1,
                    strength_1=strength_1,
                    lora_2=lora_2,
                    strength_2=strength_2,
                    steps=steps,
                    cfg=cfg,
                    sampler_name=sampler_name,
                    scheduler=scheduler,
                    cfg_norm_strength=cfg_norm_strength,
                    denoise=denoise,
                    seed_input=seed_input,
                    num_generations=num_generations,
                    resolution=resolution,
                    cache_dtype=cache_dtype,
                    session_id=self.SESSION_KEY,
                    progress=_noop_progress,
                )
                for latest_img, gallery_items, _last_state, mask_prev, zip_upd, p_html, s_msg in gen:
                    media_changed = False
                    out_updates: dict[str, Any] = {}

                    if isinstance(latest_img, Image.Image):
                        latest_seq += 1
                        latest_path = self.store.save_result_image(
                            f"qwen_latest_{job_id}_{latest_seq:03d}.png",
                            latest_img,
                            cleanup_pattern="qwen_latest_*.png",
                        )
                        out_updates["latest_qwen_image_path"] = latest_path
                        media_changed = True

                    if isinstance(gallery_items, list) and len(gallery_items) > len(saved_gallery):
                        for idx in range(len(saved_gallery), len(gallery_items)):
                            item = gallery_items[idx]
                            if not isinstance(item, (list, tuple)) or not item:
                                continue
                            g_img, g_cap = item[0], (str(item[1]) if len(item) > 1 else "")
                            if isinstance(g_img, Image.Image):
                                g_path = self.store.save_result_image(
                                    f"qwen_gallery_{job_id}_{idx:03d}.png",
                                    g_img,
                                )
                                saved_gallery_keep.add(g_path)
                                saved_gallery.append([g_path, g_cap])
                            elif isinstance(g_img, str) and Path(g_img).is_file():
                                saved_gallery_keep.add(g_img)
                                saved_gallery.append([g_img, g_cap])
                        if saved_gallery:
                            _cleanup_glob(
                                self.store.results_dir,
                                "qwen_gallery_*.png",
                                keep=saved_gallery_keep,
                            )
                            out_updates["qwen_gallery"] = list(saved_gallery)
                            media_changed = True

                    if isinstance(mask_prev, Image.Image):
                        mask_seq += 1
                        mp_path = self.store.save_result_image(
                            f"qwen_mask_preview_{job_id}_{mask_seq:03d}.png",
                            mask_prev,
                            cleanup_pattern="qwen_mask_preview_*.png",
                        )
                        out_updates["qwen_mask_preview_path"] = mp_path
                        media_changed = True

                    if _is_gr_update(zip_upd) and _gr_update_has_value(zip_upd):
                        z_val = zip_upd.get("value")
                        if isinstance(z_val, str) and Path(z_val).is_file():
                            saved_zip = self.store.save_result_file(
                                f"qwen_bulk_{job_id}.zip",
                                Path(z_val),
                                cleanup_pattern="qwen_bulk_*.zip",
                            )
                            out_updates["qwen_bulk_zip_path"] = saved_zip
                            media_changed = True
                        elif z_val is None and _gr_update_visible(zip_upd) is False:
                            prev_zip = self.store.get_snapshot()["outputs"].get("qwen_bulk_zip_path")
                            if prev_zip is not None:
                                _cleanup_glob(self.store.results_dir, "qwen_bulk_*.zip")
                                out_updates["qwen_bulk_zip_path"] = None
                                media_changed = True

                    if out_updates:
                        self.store.update_outputs(
                            persist=True,
                            progress_html=p_html,
                            status_text=s_msg,
                            **out_updates,
                        )
                    with self._lock:
                        self._progress_html = p_html
                        self._status_text = s_msg
                        self._status_rev += 1
                        if media_changed:
                            self._media_rev += 1
            except Exception as exc:  # noqa: BLE001
                err = exc
            finally:
                self._finish_job(job_id, final_err=err)

        t = threading.Thread(target=_worker, name=f"qwen-job-{job_id}", daemon=True)
        with self._lock:
            self._thread = t
            cur_html, cur_status = self._progress_html, self._status_text
        t.start()
        return cur_html, cur_status

    def start_qwen_mask_preview(
        self,
        primary_image: Any,
        bulk_files: Any,
        mask_prompt: str,
        mask_index: str,
        mask_blur: int | float,
        mask_grow: int | float,
    ) -> tuple[str, str]:
        """Start Florence-2 + SAM2 auto-mask preview in a background thread."""
        job_id = self._begin_job("Auto-Maske (Florence-2 + SAM2)", "Starte Auto-Maske...")
        if job_id is None:
            return self._busy_response()

        self.store.update_settings(
            qwen_mask_prompt=mask_prompt or "",
            qwen_mask_index=mask_index or "",
            qwen_mask_blur=mask_blur,
            qwen_mask_grow=mask_grow,
        )
        img_copy = _pil_from_any(primary_image)
        resolved_bulk = _resolve_qwen_bulk_files(bulk_files)
        bulk_paths = (
            self.store.save_bulk_files(bulk_files)
            if resolved_bulk
            else list(self.store.get_snapshot()["inputs"].get("qwen_bulk_paths") or [])
        )

        def _worker() -> None:
            err: Exception | None = None
            try:
                gen = run_qwen_auto_mask_preview(
                    primary_image=img_copy,
                    bulk_files=bulk_paths,
                    mask_prompt=mask_prompt,
                    mask_index=mask_index,
                    mask_blur=mask_blur,
                    mask_grow=mask_grow,
                    session_id=self.SESSION_KEY,
                    progress=_noop_progress,
                )
                for mask_img, p_html, s_msg in gen:
                    media_changed = False
                    out_updates: dict[str, Any] = {}
                    if isinstance(mask_img, Image.Image):
                        mp_path = self.store.save_result_image(
                            f"qwen_mask_preview_{job_id}.png",
                            mask_img,
                            cleanup_pattern="qwen_mask_preview_*.png",
                        )
                        out_updates["qwen_mask_preview_path"] = mp_path
                        media_changed = True
                    if out_updates:
                        self.store.update_outputs(
                            persist=True,
                            progress_html=p_html,
                            status_text=s_msg,
                            **out_updates,
                        )
                    with self._lock:
                        self._progress_html = p_html
                        self._status_text = s_msg
                        self._status_rev += 1
                        if media_changed:
                            self._media_rev += 1
            except Exception as exc:  # noqa: BLE001
                err = exc
            finally:
                self._finish_job(job_id, final_err=err)

        t = threading.Thread(target=_worker, name=f"mask-job-{job_id}", daemon=True)
        with self._lock:
            self._thread = t
            cur_html, cur_status = self._progress_html, self._status_text
        t.start()
        return cur_html, cur_status

    def start_h3_i2v(
        self,
        start_image: Any,
        last_image: Any,
        prompt_text: str,
        audio_prompt: str,
        negative_prompt: str,
        variant: str,
        enable_audio: bool,
        duration_s: float,
        resolution_preset: str,
        aspect_preset: str,
        steps: int | float,
        cfg: float,
        sampler: str,
        scheduler: str,
        seed_input: int | float,
        ref_image: Any = None,
        cond_mode: str = H3_COND_MODE_AUTO,
        two_pass: bool = True,
        pass2_steps: int | float = H3_TURBO_PASS2_STEPS,
        pass2_denoise: float = H3_DEFAULT_PASS2_DENOISE,
        ref_image_size: str = "max",
        face_fix: bool = H3_DEFAULT_FACE_FIX,
        face_restore: float = H3_DEFAULT_FACE_RESTORE,
        face_thresh: float = H3_DEFAULT_FACE_THRESH,
    ) -> tuple[str, str]:
        """Start MiniMax H3 video generation in a background thread."""
        norm_variant = _normalize_h3_variant(variant)
        norm_res = _normalize_h3_resolution(resolution_preset)
        norm_cond = _normalize_h3_cond_mode(cond_mode)
        audio_on = bool(enable_audio)
        use_two_pass = bool(two_pass)
        label = (
            "MiniMax H3 · 10Eros-Max (2-Pass HD + Ton)"
            if (use_two_pass and audio_on)
            else (
                "MiniMax H3 · 10Eros-Max (2-Pass HD, ohne Ton)"
                if use_two_pass
                else (
                    "MiniMax H3 · 10Eros-Max (Bild → Video + Ton)"
                    if audio_on
                    else "MiniMax H3 · 10Eros-Max (Bild → Video, ohne Ton)"
                )
            )
        )
        job_id = self._begin_job(label, "Starte Videogenerierung...")
        if job_id is None:
            return self._busy_response()

        self.store.update_settings(
            h3_prompt=prompt_text or "",
            h3_audio_prompt=audio_prompt or "",
            h3_neg_prompt=negative_prompt or "",
            h3_variant=norm_variant,
            h3_audio_enabled=audio_on,
            h3_two_pass=use_two_pass,
            h3_cond_mode=norm_cond,
            h3_pass2_steps=pass2_steps,
            h3_pass2_denoise=pass2_denoise,
            h3_ref_image_size=ref_image_size,
            h3_face_fix=bool(face_fix),
            h3_face_restore=face_restore,
            h3_face_thresh=face_thresh,
            h3_duration=duration_s,
            h3_resolution=norm_res,
            h3_aspect=aspect_preset,
            h3_steps=steps,
            h3_cfg=cfg,
            h3_sampler=sampler,
            h3_scheduler=scheduler,
            h3_seed=seed_input,
        )

        first_copy = _pil_from_any(start_image)
        last_copy = _pil_from_any(last_image)
        ref_copy = _pil_from_any(ref_image)

        def _worker() -> None:
            err: Exception | None = None
            try:
                gen = run_h3_i2v(
                    start_image=first_copy,
                    last_image=last_copy,
                    prompt_text=prompt_text,
                    audio_prompt=audio_prompt,
                    negative_prompt=negative_prompt,
                    variant=norm_variant,
                    enable_audio=audio_on,
                    duration_s=duration_s,
                    resolution_preset=norm_res,
                    aspect_preset=aspect_preset,
                    steps=steps,
                    cfg=cfg,
                    sampler=sampler,
                    scheduler=scheduler,
                    seed_input=seed_input,
                    session_id=self.SESSION_KEY,
                    progress=_noop_progress,
                    ref_image=ref_copy,
                    cond_mode=norm_cond,
                    two_pass=use_two_pass,
                    pass2_steps=pass2_steps,
                    pass2_denoise=pass2_denoise,
                    ref_image_size=ref_image_size,
                    face_fix=bool(face_fix),
                    face_restore=face_restore,
                    face_thresh=face_thresh,
                )
                for video_path, p_html, s_msg in gen:
                    media_changed = False
                    out_updates: dict[str, Any] = {}
                    if isinstance(video_path, str) and video_path and Path(video_path).is_file():
                        ext = Path(video_path).suffix or ".mp4"
                        saved_vid = self.store.save_result_file(
                            f"h3_video_{job_id}{ext}",
                            Path(video_path),
                            cleanup_pattern="h3_video_*",
                        )
                        out_updates["h3_video_path"] = saved_vid
                        media_changed = True
                    if out_updates:
                        self.store.update_outputs(
                            persist=True,
                            progress_html=p_html,
                            status_text=s_msg,
                            **out_updates,
                        )
                    with self._lock:
                        self._progress_html = p_html
                        self._status_text = s_msg
                        self._status_rev += 1
                        if media_changed:
                            self._media_rev += 1
            except Exception as exc:  # noqa: BLE001
                err = exc
            finally:
                self._finish_job(job_id, final_err=err)

        t = threading.Thread(target=_worker, name=f"h3-job-{job_id}", daemon=True)
        with self._lock:
            self._thread = t
            cur_html, cur_status = self._progress_html, self._status_text
        t.start()
        return cur_html, cur_status

    def start_h3_face_fix(
        self,
        start_image: Any,
        ref_image: Any = None,
        face_restore: float = H3_DEFAULT_FACE_RESTORE,
        face_thresh: float = H3_DEFAULT_FACE_THRESH,
    ) -> tuple[str, str]:
        """Run Start-Frame Face-Fix on the latest generated H3 video in a background thread."""
        job_id = self._begin_job("Face-Fix (Startbild-Gesichts-Lock)", "Starte Face-Fix...")
        if job_id is None:
            return self._busy_response()

        self.store.update_settings(
            h3_face_restore=face_restore,
            h3_face_thresh=face_thresh,
        )
        snap = self.store.get_snapshot()
        target_video = snap["outputs"].get("h3_video_path")
        first_copy = _pil_from_any(start_image) or _pil_from_any(snap["inputs"].get("h3_image_path"))
        ref_copy = _pil_from_any(ref_image)

        def _worker() -> None:
            err: Exception | None = None
            try:
                gen = run_h3_face_fix_existing(
                    video_path=target_video,
                    start_image=first_copy,
                    ref_image=ref_copy,
                    face_restore=face_restore,
                    face_thresh=face_thresh,
                    session_id=self.SESSION_KEY,
                    progress=_noop_progress,
                )
                for video_path, p_html, s_msg in gen:
                    media_changed = False
                    out_updates: dict[str, Any] = {}
                    if isinstance(video_path, str) and video_path and Path(video_path).is_file():
                        ext = Path(video_path).suffix or ".mp4"
                        saved_vid = self.store.save_result_file(
                            f"h3_video_{job_id}{ext}",
                            Path(video_path),
                            cleanup_pattern="h3_video_*",
                        )
                        out_updates["h3_video_path"] = saved_vid
                        media_changed = True
                    if out_updates:
                        self.store.update_outputs(
                            persist=True,
                            progress_html=p_html,
                            status_text=s_msg,
                            **out_updates,
                        )
                    with self._lock:
                        self._progress_html = p_html
                        self._status_text = s_msg
                        self._status_rev += 1
                        if media_changed:
                            self._media_rev += 1
            except Exception as exc:  # noqa: BLE001
                err = exc
            finally:
                self._finish_job(job_id, final_err=err)

        t = threading.Thread(target=_worker, name=f"h3-ff-job-{job_id}", daemon=True)
        with self._lock:
            self._thread = t
            cur_html, cur_status = self._progress_html, self._status_text
        t.start()
        return cur_html, cur_status

    def start_h3_enhance(
        self,
        start_image: Any,
        last_image: Any,
        prompt_text: str,
        audio_prompt: str,
        duration_s: float,
        enable_audio: bool,
    ) -> tuple[str, str]:
        """Run the local VLM prompt enhancer in a background thread."""
        job_id = self._begin_job("Prompt-KI (MiniMax H3)", "Analysiere Startbild & Stichworte...")
        if job_id is None:
            return self._busy_response()

        first_copy = _pil_from_any(start_image)
        last_copy = _pil_from_any(last_image)

        def _worker() -> None:
            err: Exception | None = None
            try:
                gen = enhance_h3_prompt(
                    start_image=first_copy,
                    last_image=last_copy,
                    prompt_text=prompt_text,
                    audio_prompt=audio_prompt,
                    duration_s=duration_s,
                    enable_audio=enable_audio,
                )
                for new_vid_upd, new_aud_upd, s_msg in gen:
                    if self._cancel_event.is_set():
                        cancel_html = render_progress_html(
                            "Prompt-KI (MiniMax H3)",
                            detail="Abgebrochen",
                            percent=0.0,
                            state="cancelled",
                        )
                        with self._lock:
                            self._progress_html = cancel_html
                            self._status_text = "Prompt-Verbesserung abgebrochen."
                            self._status_rev += 1
                        break
                    enhanced_changed = False
                    setting_updates: dict[str, Any] = {}
                    if _gr_update_has_value(new_vid_upd):
                        setting_updates["h3_prompt"] = str(new_vid_upd["value"] or "")
                        enhanced_changed = True
                    elif isinstance(new_vid_upd, str) and new_vid_upd:
                        setting_updates["h3_prompt"] = new_vid_upd
                        enhanced_changed = True
                    if _gr_update_has_value(new_aud_upd):
                        setting_updates["h3_audio_prompt"] = str(new_aud_upd["value"] or "")
                        enhanced_changed = True
                    elif isinstance(new_aud_upd, str) and new_aud_upd:
                        setting_updates["h3_audio_prompt"] = new_aud_upd
                        enhanced_changed = True
                    if setting_updates:
                        self.store.update_settings(**setting_updates)

                    if enhanced_changed:
                        p_html = render_progress_html(
                            "Prompt-KI (MiniMax H3)",
                            detail="Prompt verbessert & gespeichert",
                            percent=100.0,
                            state="done",
                        )
                    elif str(s_msg).startswith("FEHLER") or str(s_msg).startswith("Bitte zuerst"):
                        p_html = render_progress_html(
                            "Prompt-KI (MiniMax H3)",
                            detail=str(s_msg)[:120],
                            percent=0.0,
                            state="error" if str(s_msg).startswith("FEHLER") else "idle",
                        )
                    else:
                        p_html = render_progress_html(
                            "Prompt-KI (MiniMax H3)",
                            detail=str(s_msg)[:120],
                            percent=40.0,
                            state="running",
                        )
                    with self._lock:
                        self._progress_html = p_html
                        self._status_text = s_msg
                        self._status_rev += 1
                        if enhanced_changed:
                            self._enhance_rev += 1
            except Exception as exc:  # noqa: BLE001
                err = exc
            finally:
                self._finish_job(job_id, final_err=err)

        t = threading.Thread(target=_worker, name=f"enhance-job-{job_id}", daemon=True)
        with self._lock:
            self._thread = t
            cur_html, cur_status = self._progress_html, self._status_text
        t.start()
        return cur_html, cur_status


_SESSION_STORE = SingleSessionStore(UI_STATE_DIR)
_JOB_MANAGER = SingleSessionJobManager(_SESSION_STORE)


def _persist_setting(key: str, value: Any) -> None:
    """Persist a single scalar UI setting to the global SingleSessionStore."""
    _SESSION_STORE.update_settings(**{key: value})


def _apply_qwen_preset_and_persist(preset: str, current_denoise: float | None = None) -> tuple[Any, ...]:
    """Apply a Qwen preset and immediately persist every changed setting to disk."""
    res = apply_qwen_preset(preset, current_denoise)
    key_order = (
        "qwen_lora_1",
        "qwen_strength_1",
        "qwen_lora_2",
        "qwen_strength_2",
        "qwen_steps",
        "qwen_cfg",
        "qwen_sampler",
        "qwen_scheduler",
        "qwen_cfg_norm",
        "qwen_realism",
        "qwen_neg_prompt",
        "qwen_resolution",
        "qwen_unet",
        "qwen_prompt",
        "qwen_cache_dtype",
        "qwen_num_generations",
        "qwen_denoise",
        "qwen_turbo",
    )
    updates: dict[str, Any] = {}
    for key, item in zip(key_order, res[:-1]):
        has_val, val = _extract_update_value(item)
        if has_val:
            updates[key] = val
    if updates:
        _SESSION_STORE.update_settings(**updates)
    status = str(res[-1])
    if not _JOB_MANAGER.is_running():
        _JOB_MANAGER.set_status(status, persist=True)
    return res


def _toggle_qwen_turbo_and_persist(turbo_enabled: bool) -> tuple[Any, ...]:
    """Toggle Qwen 8-step Turbo mode and persist all updated parameters."""
    res = toggle_qwen_turbo(turbo_enabled)
    key_order = (
        "qwen_lora_2",
        "qwen_strength_2",
        "qwen_steps",
        "qwen_cfg",
        "qwen_sampler",
        "qwen_scheduler",
    )
    updates: dict[str, Any] = {"qwen_turbo": bool(turbo_enabled)}
    for key, item in zip(key_order, res[:-1]):
        has_val, val = _extract_update_value(item)
        if has_val:
            updates[key] = val
    _SESSION_STORE.update_settings(**updates)
    status = str(res[-1])
    if not _JOB_MANAGER.is_running():
        _JOB_MANAGER.set_status(status, persist=True)
    return res


def _on_h3_variant_input_and_persist(variant: str) -> tuple[Any, Any, Any, Any, str]:
    """Switch MiniMax H3 Turbo/Quality settings and persist them."""
    norm = _normalize_h3_variant(variant)
    if norm == H3_VARIANT_QUALITY:
        steps, sampler, scheduler = H3_QUALITY_STEPS, H3_QUALITY_SAMPLER, H3_QUALITY_SCHEDULER
        p2_steps = H3_QUALITY_PASS2_STEPS
        status = (
            f"MiniMax H3 Modus: Qualität (raw_v1.0_ref2va, {steps} Steps, {sampler}/{scheduler}, "
            f"Pass-2: {p2_steps} Steps)"
        )
    else:
        steps, sampler, scheduler = H3_TURBO_STEPS, H3_TURBO_SAMPLER, H3_TURBO_SCHEDULER
        p2_steps = H3_TURBO_PASS2_STEPS
        status = (
            f"MiniMax H3 Modus: Turbo ({steps} Steps, {sampler}/{scheduler}, "
            f"Pass-2: {p2_steps} Steps)"
        )
    _SESSION_STORE.update_settings(
        h3_variant=norm,
        h3_steps=steps,
        h3_sampler=sampler,
        h3_scheduler=scheduler,
        h3_pass2_steps=p2_steps,
    )
    if not _JOB_MANAGER.is_running():
        _JOB_MANAGER.set_status(status, persist=True)
    return (
        gr.update(value=steps),
        gr.update(value=sampler),
        gr.update(value=scheduler),
        gr.update(value=p2_steps),
        status,
    )


def _on_h3_audio_input_and_persist(enabled: bool) -> tuple[Any, Any]:
    """Toggle native H3 audio generation and persist the choice."""
    on = bool(enabled)
    _SESSION_STORE.update_settings(h3_audio_enabled=on)
    return (
        gr.update(visible=on),
        gr.update(value=H3_RUN_LABEL_WITH_AUDIO if on else H3_RUN_LABEL_NO_AUDIO),
    )


def _on_qwen_image_input(image: Image.Image | None, mode: str) -> str:
    """Persist <image1>, clear obsolete painted mask, and update mask editor preview if active."""
    _SESSION_STORE.save_input_image("qwen_image", image)
    _SESSION_STORE.save_painted_mask_data_url(None)
    if mode != QWEN_MODE_INPAINT_MANUAL:
        return ""
    if image is None:
        return ""
    return image_to_data_url(make_editor_preview(image))


def _on_qwen_image_clear() -> str:
    """Clear persisted <image1> and painted mask."""
    _SESSION_STORE.save_input_image("qwen_image", None)
    _SESSION_STORE.save_painted_mask_data_url(None)
    return ""


def _on_qwen_mode_editor_restore(mode: str) -> tuple[str, str]:
    """Return persisted background + mask data URLs when switching into manual inpainting."""
    if mode != QWEN_MODE_INPAINT_MANUAL:
        return "", ""
    return (
        _SESSION_STORE.get_mask_editor_bg_data_url(),
        _SESSION_STORE.get_painted_mask_data_url(),
    )


def _on_qwen_editor_reload(image: Image.Image | None, mode: str) -> Any:
    """Reload <image1> into the canvas editor and reset the persisted painted mask."""
    _SESSION_STORE.save_painted_mask_data_url(None)
    return load_image_into_mask_editor(image, mode)


def _on_sync_painted_mask(mask_data_url: str | None) -> None:
    """Persist canvas mask data URL triggered by debounced client auto-sync."""
    _SESSION_STORE.save_painted_mask_data_url(mask_data_url)


def _on_bulk_upload(files: Any) -> None:
    _SESSION_STORE.save_bulk_files(files)


def _on_bulk_clear() -> None:
    _SESSION_STORE.clear_bulk_files()


def _on_viewer_autorefresh_input(enabled: bool) -> Any:
    _SESSION_STORE.update_settings(viewer_autorefresh=bool(enabled))
    return on_toggle_viewer_autorefresh(enabled)


def _on_viewer_load_refresh(
    prev_sig: str,
    current_video: str | None,
    current_selected_path: str | None = None,
    direct_delete: bool = False,
    current_bulk_selected: list[str] | None = None,
) -> tuple[Any, ...]:
    s = _SESSION_STORE.get_snapshot()["settings"]
    return refresh_output_viewer(
        filter_text=str(s.get("viewer_filter") or ""),
        limit_choice=s.get("viewer_limit", 50),
        prev_sig=prev_sig,
        current_video=current_video,
        current_selected_path=current_selected_path,
        direct_delete=direct_delete,
        current_bulk_selected=current_bulk_selected,
        force=True,
    )


def _build_studio_load_tuple(
    snap: dict[str, Any], live: dict[str, Any]
) -> tuple[Any, ...]:
    """Assemble the complete 77-item UI restore tuple for demo.load and session reset."""
    s = snap["settings"]
    inp = snap["inputs"]
    out = snap["outputs"]

    model_val = s["model_select"]
    is_h3 = model_val == MODEL_H3
    qwen_mode = s["qwen_mode"]
    is_prompt = qwen_mode == QWEN_MODE_INPAINT_PROMPT
    is_manual = qwen_mode == QWEN_MODE_INPAINT_MANUAL
    is_inpaint = is_prompt or is_manual
    show_mask_preview = (not is_h3) and is_inpaint
    audio_on = bool(s["h3_audio_enabled"])

    unets = scan_qwen_unets()
    loras = scan_qwen_loras()
    gallery_pairs = [
        (pair[0], pair[1])
        for pair in (out.get("qwen_gallery") or [])
        if isinstance(pair, (list, tuple)) and len(pair) >= 2 and Path(pair[0]).is_file()
    ]
    zip_path = out.get("qwen_bulk_zip_path")
    bg_url = _SESSION_STORE.get_mask_editor_bg_data_url() if is_manual else ""
    mask_url = _SESSION_STORE.get_painted_mask_data_url() if is_manual else ""
    bulk_paths = list(inp.get("qwen_bulk_paths") or [])
    sync_state = {
        "status_rev": live["status_rev"],
        "media_rev": live["media_rev"],
        "enhance_rev": live["enhance_rev"],
    }

    return (
        gr.update(value=model_val),
        model_val,
        gr.update(visible=not is_h3),
        gr.update(visible=is_h3),
        gr.update(value=out.get("latest_qwen_image_path"), visible=not is_h3),
        gr.update(value=gallery_pairs, visible=not is_h3),
        gr.update(value=out.get("qwen_mask_preview_path"), visible=show_mask_preview),
        gr.update(visible=not is_h3),
        gr.update(value=out.get("h3_video_path"), visible=is_h3),
        gr.update(value=zip_path, visible=bool(zip_path)),
        live["progress_html"],
        live["status_text"],
        gr.update(value=qwen_mode),
        gr.update(visible=not is_manual),
        gr.update(visible=is_prompt),
        gr.update(visible=is_manual),
        gr.update(visible=is_inpaint),
        gr.update(value=inp.get("qwen_image_path")),
        gr.update(value=bulk_paths if bulk_paths else None),
        gr.update(value=inp.get("qwen_ref_image_path")),
        gr.update(value=inp.get("qwen_mask_override_path")),
        bg_url,
        mask_url,
        gr.update(value=s["qwen_mask_prompt"]),
        gr.update(value=s["qwen_mask_index"]),
        gr.update(value=s["qwen_mask_blur"]),
        gr.update(value=s["qwen_mask_grow"]),
        gr.update(value=s["qwen_prompt"]),
        gr.update(choices=unets, value=s["qwen_unet"]),
        gr.update(value=bool(s["qwen_realism"])),
        gr.update(value=bool(s["qwen_turbo"])),
        gr.update(value=s["qwen_denoise"]),
        gr.update(value=s["qwen_num_generations"]),
        gr.update(choices=loras, value=s["qwen_lora_1"]),
        gr.update(value=s["qwen_strength_1"]),
        gr.update(choices=loras, value=s["qwen_lora_2"]),
        gr.update(value=s["qwen_strength_2"]),
        gr.update(value=s["qwen_steps"]),
        gr.update(value=s["qwen_cfg"]),
        gr.update(value=s["qwen_seed"]),
        gr.update(value=s["qwen_sampler"]),
        gr.update(value=s["qwen_scheduler"]),
        gr.update(value=s["qwen_cfg_norm"]),
        gr.update(value=s["qwen_neg_prompt"]),
        gr.update(value=s["qwen_resolution"]),
        gr.update(value=s["qwen_cache_dtype"]),
        gr.update(value=s["h3_variant"]),
        gr.update(value=audio_on),
        gr.update(value=s["h3_audio_prompt"], visible=audio_on),
        gr.update(value=H3_RUN_LABEL_WITH_AUDIO if audio_on else H3_RUN_LABEL_NO_AUDIO),
        gr.update(value=inp.get("h3_image_path")),
        gr.update(value=inp.get("h3_last_image_path")),
        gr.update(value=s["h3_prompt"]),
        gr.update(value=s["h3_duration"]),
        gr.update(value=s["h3_resolution"]),
        gr.update(value=s["h3_aspect"]),
        gr.update(value=s["h3_seed"]),
        gr.update(value=s["h3_steps"]),
        gr.update(value=s["h3_sampler"]),
        gr.update(value=s["h3_scheduler"]),
        gr.update(value=s["h3_cfg"]),
        gr.update(value=s["h3_neg_prompt"]),
        gr.update(value=bool(s["h3_two_pass"])),
        gr.update(value=s["h3_cond_mode"]),
        gr.update(value=inp.get("h3_ref_image_path")),
        gr.update(value=s["h3_pass2_steps"]),
        gr.update(value=s["h3_pass2_denoise"]),
        gr.update(value=s["h3_ref_image_size"]),
        gr.update(value=bool(s["h3_face_fix"])),
        gr.update(value=s["h3_face_restore"]),
        gr.update(value=s["h3_face_thresh"]),
        gr.update(visible=is_h3),
        gr.update(value=s["viewer_filter"]),
        gr.update(value=s["viewer_limit"]),
        gr.update(value=bool(s["viewer_autorefresh"])),
        gr.Timer(active=bool(s["viewer_autorefresh"])),
        sync_state,
    )


def on_studio_load() -> tuple[Any, ...]:
    """Restore the single persistent server session onto any newly opened browser tab."""
    snap = _SESSION_STORE.get_snapshot()
    live = _JOB_MANAGER.get_live_state()
    return _build_studio_load_tuple(snap, live)


def on_studio_sync_tick(client_sync: dict[str, int] | None) -> tuple[Any, ...]:
    """Flicker-free 1.5s sync tick pushing live job progress, media results, and enhanced prompts."""
    live = _JOB_MANAGER.get_live_state()
    c = client_sync if isinstance(client_sync, dict) else {}
    c_status = int(c.get("status_rev", -1))
    c_media = int(c.get("media_rev", -1))
    c_enhance = int(c.get("enhance_rev", -1))

    s_rev = live["status_rev"]
    m_rev = live["media_rev"]
    e_rev = live["enhance_rev"]

    if c_status == s_rev and c_media == m_rev and c_enhance == e_rev:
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
            gr.update(),
        )

    out = live["outputs"]
    if m_rev != c_media:
        gallery_pairs = [
            (pair[0], pair[1])
            for pair in (out.get("qwen_gallery") or [])
            if isinstance(pair, (list, tuple)) and len(pair) >= 2 and Path(pair[0]).is_file()
        ]
        zip_path = out.get("qwen_bulk_zip_path")
        latest_upd: Any = gr.update(value=out.get("latest_qwen_image_path"))
        gallery_upd: Any = gr.update(value=gallery_pairs)
        mask_prev_upd: Any = gr.update(value=out.get("qwen_mask_preview_path"))
        zip_upd: Any = gr.update(value=zip_path, visible=bool(zip_path))
        video_upd: Any = gr.update(value=out.get("h3_video_path"))
    else:
        latest_upd = gr.update()
        gallery_upd = gr.update()
        mask_prev_upd = gr.update()
        zip_upd = gr.update()
        video_upd = gr.update()

    if s_rev != c_status:
        prog_upd: Any = live["progress_html"]
        status_upd: Any = live["status_text"]
    else:
        prog_upd = gr.update()
        status_upd = gr.update()

    if c_enhance >= 0 and e_rev != c_enhance:
        h3_p_upd: Any = gr.update(value=live["h3_prompt"])
        h3_a_upd: Any = gr.update(value=live["h3_audio_prompt"])
    else:
        h3_p_upd = gr.update()
        h3_a_upd = gr.update()

    new_sync = {
        "status_rev": s_rev,
        "media_rev": m_rev,
        "enhance_rev": e_rev,
    }
    return (
        latest_upd,
        gallery_upd,
        mask_prev_upd,
        zip_upd,
        video_upd,
        prog_upd,
        status_upd,
        h3_p_upd,
        h3_a_upd,
        new_sync,
    )


def on_reset_session() -> tuple[Any, ...]:
    """Reset persisted settings and uploaded inputs (never touching /workspace/output)."""
    if _JOB_MANAGER.is_running():
        snap = _SESSION_STORE.get_snapshot()
        live = _JOB_MANAGER.get_live_state()
        live["status_text"] = (
            "Reset abgebrochen: Es läuft gerade ein Hintergrund-Job. Bitte zuerst „■ Abbrechen“ klicken."
        )
        return _build_studio_load_tuple(snap, live)
    snap = _SESSION_STORE.reset_inputs_and_settings()
    _JOB_MANAGER.set_status(
        snap["outputs"]["status_text"],
        progress_html=snap["outputs"]["progress_html"],
        persist=False,
    )
    _JOB_MANAGER.note_media_changed()
    live = _JOB_MANAGER.get_live_state()
    return _build_studio_load_tuple(snap, live)


def _sync_state_from_job_manager() -> dict[str, int]:
    s_rev, m_rev, e_rev = _JOB_MANAGER.get_revs()
    return {"status_rev": s_rev, "media_rev": m_rev, "enhance_rev": e_rev}


def _on_start_qwen_edit(*args: Any) -> tuple[str, str, dict[str, int]]:
    p_html, s_msg = _JOB_MANAGER.start_qwen_edit(*args)
    return p_html, s_msg, _sync_state_from_job_manager()


def _on_start_qwen_mask_preview(*args: Any) -> tuple[str, str, dict[str, int]]:
    p_html, s_msg = _JOB_MANAGER.start_qwen_mask_preview(*args)
    return p_html, s_msg, _sync_state_from_job_manager()


def _on_start_h3_i2v(*args: Any) -> tuple[str, str, dict[str, int]]:
    p_html, s_msg = _JOB_MANAGER.start_h3_i2v(*args)
    return p_html, s_msg, _sync_state_from_job_manager()


def _on_start_h3_enhance(*args: Any) -> tuple[str, str, dict[str, int]]:
    p_html, s_msg = _JOB_MANAGER.start_h3_enhance(*args)
    return p_html, s_msg, _sync_state_from_job_manager()


def _on_start_h3_face_fix(*args: Any) -> tuple[str, str, dict[str, int]]:
    p_html, s_msg = _JOB_MANAGER.start_h3_face_fix(*args)
    return p_html, s_msg, _sync_state_from_job_manager()


def build_ui() -> gr.Blocks:
    """Create the single-session, mobile-friendly Gradio Blocks UI for Qwen-Image-2.1 and MiniMax H3."""
    initial_loras = scan_qwen_loras()
    initial_qwen_unets = scan_qwen_unets()
    snap = _SESSION_STORE.get_snapshot()
    init_s = snap["settings"]
    init_out = snap["outputs"]

    default_model = init_s["model_select"]
    init_is_h3 = default_model == MODEL_H3
    default_qwen_mode = init_s["qwen_mode"]
    init_is_prompt = default_qwen_mode == QWEN_MODE_INPAINT_PROMPT
    init_is_manual = default_qwen_mode == QWEN_MODE_INPAINT_MANUAL
    init_is_inpaint = init_is_prompt or init_is_manual
    init_audio_on = bool(init_s["h3_audio_enabled"])

    blocks_kwargs: dict[str, Any] = {
        "title": "Qwen-Image-2.1 & MiniMax H3 Studio",
        "delete_cache": (1800, 3600),
    }
    if not _launch_accepts_css():
        try:
            if "css" in inspect.signature(gr.Blocks.__init__).parameters:
                blocks_kwargs["css"] = CUSTOM_CSS
        except (TypeError, ValueError):
            pass

    def _bind_scalar_setting(comp: Any, key: str, *, use_blur: bool = False) -> None:
        comp.input(
            fn=lambda v, _k=key: _persist_setting(_k, v),
            inputs=[comp],
            outputs=[],
            trigger_mode="always_last",
            show_progress="hidden",
        )
        if use_blur and hasattr(comp, "blur"):
            comp.blur(
                fn=lambda v, _k=key: _persist_setting(_k, v),
                inputs=[comp],
                outputs=[],
                queue=False,
                show_progress="hidden",
            )

    with gr.Blocks(**blocks_kwargs) as demo:
        last_qwen_image_state = gr.State(value=None)
        active_model_state = gr.State(value=default_model)
        client_sync_state = gr.State(
            value={"status_rev": -1, "media_rev": -1, "enhance_rev": -1}
        )
        studio_sync_timer = gr.Timer(value=STUDIO_SYNC_INTERVAL_S, active=True)

        gr.HTML(value=STUDIO_HEADER_HTML)

        with gr.Tabs():
            with gr.Tab("Studio (Generierung)"):
                with gr.Row(elem_classes=["studio-topbar"]):
                    model_select = gr.Dropdown(
                        choices=[MODEL_QWEN, MODEL_H3],
                        value=default_model,
                        label="Aktives Modell",
                        interactive=True,
                        scale=3,
                    )
                    interrupt_all_btn = gr.Button(
                        "■ Stopp",
                        variant="stop",
                        scale=1,
                    )
                    free_vram_btn = gr.Button(
                        "VRAM leeren",
                        variant="secondary",
                        scale=1,
                    )

                with gr.Row():
                    with gr.Column(scale=5):
                        with gr.Column(visible=not init_is_h3) as qwen_panel:
                            gr.Markdown(
                                "### ① Modus & Bild",
                                elem_classes=["studio-section-title"],
                            )
                            qwen_mode_in = gr.Radio(
                                choices=QWEN_MODE_CHOICES,
                                value=default_qwen_mode,
                                label="Modus (Edit / Inpainting)",
                            )
                            qwen_image_in = gr.Image(
                                label="Eingabebild (<image1>) – leer lassen für T2I",
                                type="pil",
                                image_mode="RGB",
                                sources=("upload", "clipboard"),
                                height=280,
                                elem_classes=["studio-media-in"],
                                visible=True,
                            )
                            with gr.Accordion(
                                "Bulk-Modus (mehrere Bilder gleichzeitig)",
                                open=False,
                                visible=not init_is_manual,
                            ) as qwen_bulk_accordion:
                                qwen_bulk_images_in = gr.File(
                                    label="Bulk-Eingabebilder (überschreibt Einzelbild)",
                                    file_count="multiple",
                                    file_types=["image"],
                                    type="filepath",
                                )
                            with gr.Accordion(
                                "Referenzbild (<image2>, optional)", open=False
                            ):
                                qwen_ref_image_in = gr.Image(
                                    label="Referenzbild (<image2>)",
                                    type="pil",
                                    image_mode="RGB",
                                    sources=("upload", "clipboard"),
                                    height=240,
                                    elem_classes=["studio-media-in"],
                                )

                            with gr.Group(visible=init_is_prompt) as qwen_inpaint_prompt_group:
                                gr.Markdown(
                                    "### ② Maske (Auto-Maske per Prompt)",
                                    elem_classes=["studio-section-title"],
                                )
                                with gr.Row():
                                    qwen_mask_prompt_in = gr.Textbox(
                                        label="Masken-Prompt (englisch)",
                                        value=init_s["qwen_mask_prompt"],
                                        placeholder="z. B. clothing, shirt, dress, bikini",
                                        scale=3,
                                    )
                                    qwen_mask_index_in = gr.Textbox(
                                        label="Index",
                                        value=init_s["qwen_mask_index"],
                                        placeholder="leer = alle",
                                        scale=1,
                                    )
                                qwen_preview_mask_btn = gr.Button(
                                    "Nur Maske testen (Vorschau)",
                                    variant="secondary",
                                )

                            with gr.Group(visible=init_is_manual) as qwen_inpaint_manual_group:
                                gr.Markdown(
                                    "### ② Maske (Manuell per Pinsel)",
                                    elem_classes=["studio-section-title"],
                                )
                                qwen_editor_load_btn = gr.Button(
                                    "Bild neu laden / Maske zurücksetzen",
                                    variant="secondary",
                                )
                                gr.HTML(
                                    value=QWEN_MASK_PAINTER_HTML,
                                    elem_id=QWEN_MASK_PAINTER_HOST_ID,
                                )
                                qwen_mask_sync_btn = gr.Button(
                                    "sync",
                                    elem_id=QWEN_MASK_SYNC_BTN_ID,
                                    elem_classes=["qwen-hidden-bridge"],
                                )
                                qwen_mask_bg_in = gr.Textbox(
                                    value="",
                                    show_label=False,
                                    container=False,
                                    interactive=False,
                                    lines=1,
                                    max_lines=1,
                                    elem_classes=["qwen-hidden-bridge"],
                                )
                                qwen_mask_restore_in = gr.Textbox(
                                    value="",
                                    show_label=False,
                                    container=False,
                                    interactive=False,
                                    lines=1,
                                    max_lines=1,
                                    elem_classes=["qwen-hidden-bridge"],
                                )
                                qwen_mask_data_in = gr.Textbox(
                                    value="",
                                    show_label=False,
                                    container=False,
                                    interactive=False,
                                    lines=1,
                                    max_lines=1,
                                    elem_classes=["qwen-hidden-bridge"],
                                )
                                with gr.Accordion(
                                    "Fertige binäre Maske hochladen (optional)",
                                    open=False,
                                ):
                                    qwen_mask_override_in = gr.Image(
                                        label="Binäre Maske (Weiß = Inpaint, Schwarz = Original)",
                                        type="pil",
                                        image_mode="L",
                                        sources=("upload", "clipboard"),
                                        height=220,
                                        elem_classes=["studio-media-in"],
                                    )

                            with gr.Group(visible=init_is_inpaint) as qwen_inpaint_controls_group:
                                with gr.Row():
                                    qwen_mask_blur_in = gr.Slider(
                                        label="Mask Blur (px)",
                                        minimum=0,
                                        maximum=32,
                                        step=1,
                                        value=init_s["qwen_mask_blur"],
                                    )
                                    qwen_mask_grow_in = gr.Slider(
                                        label="Mask Grow (px)",
                                        minimum=0,
                                        maximum=24,
                                        step=1,
                                        value=init_s["qwen_mask_grow"],
                                    )

                            gr.Markdown(
                                "### ③ Prompt & Presets",
                                elem_classes=["studio-section-title"],
                            )
                            qwen_prompt_in = gr.Textbox(
                                label="Änderungs-Prompt",
                                lines=3,
                                value=init_s["qwen_prompt"],
                                placeholder="Beschreibe gezielt was geändert wird (bei 2 Bildern <image1>/<image2>).",
                            )
                            with gr.Row(elem_classes=["studio-preset-grid"]):
                                qwen_preset_turbo_btn = gr.Button("Turbo", variant="secondary")
                                qwen_preset_turbonu_btn = gr.Button("turbonu", variant="secondary")
                                qwen_preset_quality_btn = gr.Button("Max-Qualität", variant="secondary")
                                qwen_preset_nacktscanner_btn = gr.Button("nacktscanner", variant="secondary")
                                qwen_preset_nacktscanner_quality_btn = gr.Button("nacktscanner quality", variant="secondary")
                                qwen_preset_breast_sag_btn = gr.Button("Quality Breast sag", variant="secondary")
                                qwen_preset_transbikini_btn = gr.Button("transbikini", variant="secondary")

                            with gr.Accordion("Preset-Übersicht (Details)", open=False):
                                gr.Markdown(
                                    "| Preset | Steps / CFG | Modell / LoRAs | Sampler | Auflösung / Varianten |\n"
                                    "| --- | --- | --- | --- | --- |\n"
                                    "| **Turbo** | 8 / 1.0 | Omni 1.0 + Turbo 1.0 | euler/simple | Original / unverändert |\n"
                                    "| **turbonu** | 8 / 1.0 | BF16, Omni 1.0 + Turbo 1.0 | euler/simple | Original / 5 |\n"
                                    "| **Max-Qualität** | 26 / 3.5 | BF16, Omni 0.80 | res_multistep/simple | 1280 / 2 |\n"
                                    "| **nacktscanner** | 8 / 1.0 | BF16, Omni 1.0 + Turbo 1.0 | euler/simple | 1280 / 2 |\n"
                                    "| **nacktscanner quality** | 26 / 5.0 | BF16, Omni 1.0 | res_multistep/simple | 1280 / 2 |\n"
                                    "| **Quality Breast sag** | 26 / 3.5 | BF16, Omni 1.0 | res_multistep/simple | 1280 / 2 |\n"
                                    "| **transbikini** | 8 / 1.0 | BF16, Omni 1.0 + Turbo 1.0 | euler/simple | 1280 / 2 |"
                                )

                            with gr.Row():
                                qwen_denoise_in = gr.Slider(
                                    label="Denoising Strength",
                                    minimum=0.10,
                                    maximum=1.0,
                                    step=0.01,
                                    value=init_s["qwen_denoise"],
                                )
                                qwen_num_generations_in = gr.Slider(
                                    label="Anzahl Generierungen",
                                    minimum=1,
                                    maximum=MAX_GENERATIONS,
                                    step=1,
                                    value=init_s["qwen_num_generations"],
                                )
                            with gr.Row():
                                qwen_unet_in = gr.Dropdown(
                                    label="Qwen Diffusion-Modell",
                                    choices=initial_qwen_unets,
                                    value=init_s["qwen_unet"],
                                    scale=3,
                                )
                                qwen_realism_in = gr.Checkbox(
                                    label="Fotorealismus-Boost",
                                    value=bool(init_s["qwen_realism"]),
                                    scale=2,
                                )
                                qwen_turbo_in = gr.Checkbox(
                                    label="Turbo (8 Steps)",
                                    value=bool(init_s["qwen_turbo"]),
                                    scale=2,
                                )

                            gr.Markdown(
                                "### ④ Generieren",
                                elem_classes=["studio-section-title"],
                            )
                            with gr.Row():
                                qwen_run_btn = gr.Button(
                                    "▶ Generieren",
                                    variant="primary",
                                    scale=3,
                                )
                                qwen_cancel_btn = gr.Button(
                                    "■ Abbrechen",
                                    variant="stop",
                                    scale=1,
                                )

                            with gr.Accordion(
                                "Feineinstellungen (LoRAs, Steps, CFG, Sampler, Auflösung)",
                                open=False,
                            ):
                                qwen_refresh_btn = gr.Button("LoRAs aktualisieren", variant="secondary")
                                with gr.Row():
                                    qwen_lora_1_in = gr.Dropdown(
                                        label="LoRA 1 (Standard: Omni)",
                                        choices=initial_loras,
                                        value=init_s["qwen_lora_1"],
                                        scale=3,
                                    )
                                    qwen_strength_1_in = gr.Slider(
                                        label="Stärke 1",
                                        minimum=0.0,
                                        maximum=2.0,
                                        step=0.05,
                                        value=init_s["qwen_strength_1"],
                                        scale=2,
                                    )
                                with gr.Row():
                                    qwen_lora_2_in = gr.Dropdown(
                                        label="LoRA 2 (optional, z. B. Turbo)",
                                        choices=initial_loras,
                                        value=init_s["qwen_lora_2"],
                                        scale=3,
                                    )
                                    qwen_strength_2_in = gr.Slider(
                                        label="Stärke 2",
                                        minimum=0.0,
                                        maximum=2.0,
                                        step=0.05,
                                        value=init_s["qwen_strength_2"],
                                        scale=2,
                                    )
                                with gr.Row():
                                    qwen_steps_in = gr.Slider(
                                        label="Steps",
                                        minimum=4,
                                        maximum=50,
                                        step=1,
                                        value=init_s["qwen_steps"],
                                    )
                                    qwen_cfg_in = gr.Slider(
                                        label="CFG",
                                        minimum=1.0,
                                        maximum=10.0,
                                        step=0.5,
                                        value=init_s["qwen_cfg"],
                                    )
                                    qwen_seed_in = gr.Number(
                                        label="Seed (-1 = Zufall)",
                                        value=init_s["qwen_seed"],
                                        precision=0,
                                    )
                                with gr.Row():
                                    qwen_sampler_in = gr.Dropdown(
                                        label="Sampler",
                                        choices=QWEN_SAMPLER_CHOICES,
                                        value=init_s["qwen_sampler"],
                                    )
                                    qwen_scheduler_in = gr.Dropdown(
                                        label="Scheduler",
                                        choices=QWEN_SCHEDULER_CHOICES,
                                        value=init_s["qwen_scheduler"],
                                    )
                                    qwen_cfg_norm_in = gr.Slider(
                                        label="CFGNorm Stärke",
                                        minimum=0.0,
                                        maximum=2.0,
                                        step=0.05,
                                        value=init_s["qwen_cfg_norm"],
                                    )
                                qwen_neg_prompt_in = gr.Textbox(
                                    label="Negativ-Prompt (aktiv ab CFG > 1.0)",
                                    lines=2,
                                    value=init_s["qwen_neg_prompt"],
                                    placeholder=QWEN_REALISM_NEG_DEFAULT,
                                )
                                with gr.Row():
                                    qwen_resolution_in = gr.Dropdown(
                                        label="Ziel-Auflösung (Pixelbudget)",
                                        choices=[0, 1024, 1280, 1536, 2048],
                                        value=init_s["qwen_resolution"],
                                    )
                                    qwen_cache_dtype_in = gr.Dropdown(
                                        label="KV-Cache Präzision",
                                        choices=["default", "int8", "int4"],
                                        value=init_s["qwen_cache_dtype"],
                                    )

                        with gr.Column(visible=init_is_h3) as h3_panel:
                            h3_variant_in = gr.Radio(
                                choices=[H3_VARIANT_TURBO, H3_VARIANT_QUALITY],
                                value=init_s["h3_variant"],
                                label="MiniMax H3 / 10Eros-Max Modus",
                            )
                            with gr.Row():
                                h3_audio_enabled_in = gr.Checkbox(
                                    label="🔊 Nativen H3-Ton (Audio) generieren",
                                    value=init_audio_on,
                                )
                                h3_two_pass_in = gr.Checkbox(
                                    label="✨ 2-Pass 3D-Latent-Upscaler (schärfere Gesichter)",
                                    value=bool(init_s["h3_two_pass"]),
                                )
                                h3_face_fix_in = gr.Checkbox(
                                    label="👤 Gesicht(er) aus Startbild fixieren (Face-Fix)",
                                    value=bool(init_s["h3_face_fix"]),
                                )
                            h3_cond_mode_in = gr.Dropdown(
                                label="Conditioning / Identitäts-Anker",
                                choices=H3_COND_MODE_CHOICES,
                                value=init_s["h3_cond_mode"],
                            )
                            gr.Markdown(
                                "### ① Startbild, Gesichts-Referenz & Endbild",
                                elem_classes=["studio-section-title"],
                            )
                            h3_image_in = gr.Image(
                                label="Startbild (First Frame / <Picture 1>)",
                                type="pil",
                                image_mode="RGB",
                                sources=("upload", "clipboard"),
                                height=280,
                                elem_classes=["studio-media-in"],
                            )
                            with gr.Accordion(
                                "Endbild & Gesichts-Referenz (optional, Identitäts-Anker)",
                                open=False,
                            ):
                                h3_ref_image_in = gr.Image(
                                    label="Gesichts-Referenz / Close-up (<Picture 2>, optional)",
                                    type="pil",
                                    image_mode="RGB",
                                    sources=("upload", "clipboard"),
                                    height=240,
                                    elem_classes=["studio-media-in"],
                                )
                                h3_last_image_in = gr.Image(
                                    label="Endbild (Last Frame, optional)",
                                    type="pil",
                                    image_mode="RGB",
                                    sources=("upload", "clipboard"),
                                    height=240,
                                    elem_classes=["studio-media-in"],
                                )
                            gr.Markdown(
                                "### ② Video- & Audio-Prompt",
                                elem_classes=["studio-section-title"],
                            )
                            h3_prompt_in = gr.Textbox(
                                label="Video- & Kamera-Prompt",
                                lines=3,
                                value=init_s["h3_prompt"],
                                placeholder="Szene, Kamerabewegung und Aktion auf Englisch (oder Stichworte + KI-Button).",
                            )
                            h3_audio_prompt_in = gr.Textbox(
                                label="Audio-Prompt (optional, Stereo-Ton)",
                                lines=2,
                                value=init_s["h3_audio_prompt"],
                                placeholder="Sprache, Atem, Raumklang, Geräusche...",
                                visible=init_audio_on,
                            )
                            h3_enhance_btn = gr.Button(
                                "✨ Prompt verbessern (KI)",
                                variant="secondary",
                            )
                            gr.Markdown(
                                "### ③ Format & Dauer",
                                elem_classes=["studio-section-title"],
                            )
                            with gr.Row():
                                h3_duration_in = gr.Slider(
                                    label="Videodauer (s @ 24 FPS)",
                                    minimum=2.0,
                                    maximum=15.0,
                                    step=0.5,
                                    value=init_s["h3_duration"],
                                )
                                h3_resolution_in = gr.Dropdown(
                                    label="Auflösung",
                                    choices=H3_RES_CHOICES,
                                    value=init_s["h3_resolution"],
                                )
                            with gr.Row():
                                h3_aspect_in = gr.Dropdown(
                                    label="Seitenverhältnis",
                                    choices=H3_ASPECT_CHOICES,
                                    value=init_s["h3_aspect"],
                                )
                                h3_seed_in = gr.Number(
                                    label="Seed (-1 = Zufall)",
                                    value=init_s["h3_seed"],
                                    precision=0,
                                )
                            with gr.Accordion(
                                "Erweitert (Steps, Sampler, CFG, Negativ-Prompt)",
                                open=False,
                            ):
                                with gr.Row():
                                    h3_steps_in = gr.Slider(
                                        label="Steps",
                                        minimum=4,
                                        maximum=40,
                                        step=1,
                                        value=init_s["h3_steps"],
                                    )
                                    h3_sampler_in = gr.Dropdown(
                                        label="Sampler",
                                        choices=H3_SAMPLER_CHOICES,
                                        value=init_s["h3_sampler"],
                                        allow_custom_value=True,
                                    )
                                    h3_scheduler_in = gr.Dropdown(
                                        label="Scheduler",
                                        choices=H3_SCHEDULER_CHOICES,
                                        value=init_s["h3_scheduler"],
                                        allow_custom_value=True,
                                    )
                                h3_cfg_in = gr.Slider(
                                    label="CFG Scale",
                                    minimum=1.0,
                                    maximum=6.0,
                                    step=0.5,
                                    value=init_s["h3_cfg"],
                                )
                                h3_neg_prompt_in = gr.Textbox(
                                    label="Negativ-Prompt (aktiv bei CFG > 1.0)",
                                    lines=2,
                                    value=init_s["h3_neg_prompt"],
                                )
                                with gr.Row():
                                    h3_pass2_steps_in = gr.Slider(
                                        label="Pass-2 Steps (3D-Upscale-Refinement)",
                                        minimum=2,
                                        maximum=12,
                                        step=1,
                                        value=init_s["h3_pass2_steps"],
                                    )
                                    h3_pass2_denoise_in = gr.Slider(
                                        label="Pass-2 Ziel-Sigma (Denoise, shift=12 kompensiert)",
                                        minimum=0.15,
                                        maximum=0.60,
                                        step=0.05,
                                        value=init_s["h3_pass2_denoise"],
                                    )
                                    h3_ref_image_size_in = gr.Dropdown(
                                        label="Ref2VA Referenz-Skalierung",
                                        choices=H3_REF_SIZE_CHOICES,
                                        value=init_s["h3_ref_image_size"],
                                    )
                                with gr.Row():
                                    h3_face_restore_in = gr.Slider(
                                        label="Face-Fix GFPGAN-Stärke",
                                        minimum=0.0,
                                        maximum=1.0,
                                        step=0.05,
                                        value=init_s["h3_face_restore"],
                                    )
                                    h3_face_thresh_in = gr.Slider(
                                        label="Face-Fix Match-Schwelle (Multi-Personen-Schutz)",
                                        minimum=0.10,
                                        maximum=0.50,
                                        step=0.02,
                                        value=init_s["h3_face_thresh"],
                                    )
                            gr.Markdown(
                                "### ④ Generieren",
                                elem_classes=["studio-section-title"],
                            )
                            with gr.Row():
                                h3_run_btn = gr.Button(
                                    H3_RUN_LABEL_WITH_AUDIO if init_audio_on else H3_RUN_LABEL_NO_AUDIO,
                                    variant="primary",
                                    scale=3,
                                )
                                h3_cancel_btn = gr.Button(
                                    "■ Abbrechen",
                                    variant="stop",
                                    scale=1,
                                )

                        with gr.Accordion("Session-Verwaltung", open=False):
                            gr.Markdown(
                                "Setzt alle Eingaben, Bilder, Masken und Einstellungen auf Standard zurück. "
                                "Bereits gespeicherte Dateien unter `/workspace/output` bleiben unberührt."
                            )
                            reset_session_btn = gr.Button(
                                "Eingaben & Einstellungen zurücksetzen",
                                variant="secondary",
                            )

                    with gr.Column(
                        scale=5,
                        elem_id="studio-results-col",
                        elem_classes=["studio-media-out"],
                    ):
                        progress_html_out = gr.HTML(value=init_out["progress_html"])
                        latest_result_out = gr.Image(
                            label="Aktuelles Ergebnis",
                            type="pil",
                            format="png",
                            interactive=False,
                            height=460,
                            visible=not init_is_h3,
                        )
                        video_out = gr.Video(
                            label="Generiertes Video (H.264 MP4)",
                            height=480,
                            visible=init_is_h3,
                        )
                        h3_apply_face_fix_btn = gr.Button(
                            "👤 Face-Fix jetzt auf aktuelles Video anwenden",
                            variant="secondary",
                            visible=init_is_h3,
                        )
                        send_to_video_btn = gr.Button(
                            "→ Letztes Qwen-Bild in MiniMax H3 übernehmen",
                            variant="secondary",
                            visible=not init_is_h3,
                        )
                        result_out = gr.Gallery(
                            label="Ergebnis-Galerie",
                            columns=2,
                            object_fit="contain",
                            allow_preview=True,
                            height=280,
                            visible=not init_is_h3,
                        )
                        qwen_mask_preview_out = gr.Image(
                            label="Masken-Vorschau (Inpainting)",
                            type="pil",
                            format="png",
                            interactive=False,
                            height=220,
                            visible=(not init_is_h3) and init_is_inpaint,
                        )
                        qwen_bulk_zip_out = gr.File(
                            label="Bulk-Download (ZIP)",
                            interactive=False,
                            visible=bool(init_out.get("qwen_bulk_zip_path")),
                        )
                        status_out = gr.Textbox(
                            label="Status / Fehler",
                            value=init_out["status_text"],
                            lines=4,
                            interactive=False,
                        )

            with gr.Tab("Output-Viewer (Live)"):
                viewer_paths_state = gr.State(value=[])
                viewer_sig_state = gr.State(value="")
                viewer_selected_path_state = gr.State(value=None)
                viewer_pending_delete_state = gr.State(value=None)
                viewer_timer = gr.Timer(
                    value=5.0, active=bool(init_s["viewer_autorefresh"])
                )
                viewer_src_img = gr.Image(
                    label="viewer-src-bridge",
                    type="filepath",
                    interactive=False,
                    show_label=False,
                    elem_id=OUTPUT_VIEWER_SRC_IMG_ID,
                    elem_classes=["ozv-src-bridge"],
                )
                viewer_payload_box = gr.Textbox(
                    value="",
                    show_label=False,
                    elem_classes=["qwen-hidden-bridge"],
                )
                viewer_delete_exec_btn = gr.Button(
                    "",
                    elem_id=OUTPUT_VIEWER_DELETE_EXEC_BTN_ID,
                    elem_classes=["qwen-hidden-bridge"],
                )

                with gr.Row():
                    viewer_filter_in = gr.Textbox(
                        label="Filter (Dateiname / Unterordner)",
                        placeholder="z. B. qwen21_edit, 00012 (leer = alle)",
                        value=init_s["viewer_filter"],
                        scale=3,
                    )
                    viewer_limit_in = gr.Dropdown(
                        label="Anzeige-Limit",
                        choices=VIEWER_LIMIT_CHOICES,
                        value=init_s["viewer_limit"],
                        scale=1,
                    )
                with gr.Row():
                    viewer_autorefresh_in = gr.Checkbox(
                        label="Live Auto-Refresh (alle 5 s)",
                        value=bool(init_s["viewer_autorefresh"]),
                        scale=2,
                    )
                    viewer_refresh_btn = gr.Button(
                        "Jetzt aktualisieren",
                        variant="secondary",
                        scale=1,
                    )

                viewer_info_md = gr.Markdown(
                    value=f"**Ordner:** `{OUTPUT_DIR}` — lädt..."
                )

                with gr.Row():
                    with gr.Column(scale=3):
                        viewer_gallery_out = gr.Gallery(
                            label="Live-Ordner /workspace/output (scrollbar, neueste zuerst)",
                            columns=3,
                            object_fit="contain",
                            allow_preview=False,
                            height=620,
                            elem_id="viewer-gallery",
                        )
                    with gr.Column(scale=2):
                        viewer_zoom_host = gr.HTML(
                            value=OUTPUT_VIEWER_HTML,
                            elem_id=OUTPUT_VIEWER_HOST_ID,
                        )
                        with gr.Row(elem_classes=["viewer-action-row"]):
                            viewer_prev_btn = gr.Button(
                                "◀ Zurück",
                                variant="secondary",
                                elem_id=OUTPUT_VIEWER_PREV_BTN_ID,
                                scale=1,
                            )
                            viewer_next_btn = gr.Button(
                                "Weiter ▶",
                                variant="secondary",
                                elem_id=OUTPUT_VIEWER_NEXT_BTN_ID,
                                scale=1,
                            )
                            viewer_delete_btn = gr.Button(
                                "🗑 Löschen",
                                variant="stop",
                                scale=1,
                            )
                        with gr.Group(visible=False) as viewer_delete_confirm_group:
                            viewer_delete_confirm_md = gr.Markdown(value="")
                            with gr.Row():
                                viewer_delete_confirm_btn = gr.Button(
                                    "Ja, endgültig löschen",
                                    variant="stop",
                                    scale=1,
                                )
                                viewer_delete_cancel_btn = gr.Button(
                                    "Abbrechen",
                                    variant="secondary",
                                    scale=1,
                                )
                        viewer_direct_delete_in = gr.Checkbox(
                            label="⚡ Direkt löschen (ohne Bestätigung)",
                            value=False,
                        )
                        viewer_selected_meta_md = gr.Markdown(
                            value="*Klicke links ein Bild an, um Großansicht & Metadaten anzuzeigen.*"
                        )
                        viewer_zip_btn = gr.Button(
                            "Angezeigte Bilder als ZIP packen",
                            variant="secondary",
                        )
                        viewer_zip_out = gr.File(
                            label="ZIP-Download (Output-Viewer)",
                            interactive=False,
                            visible=False,
                        )

                with gr.Accordion("🗑 Mehrere Bilder auswählen & löschen", open=False):
                    viewer_bulk_select_in = gr.CheckboxGroup(
                        label="Angezeigte Bilder zum Löschen auswählen",
                        choices=[],
                        value=[],
                    )
                    with gr.Row(elem_classes=["viewer-action-row"]):
                        viewer_bulk_select_all_btn = gr.Button(
                            "Alle angezeigten markieren",
                            variant="secondary",
                            scale=1,
                        )
                        viewer_bulk_clear_btn = gr.Button(
                            "Auswahl leeren",
                            variant="secondary",
                            scale=1,
                        )
                        viewer_bulk_delete_btn = gr.Button(
                            "🗑 Ausgewählte löschen",
                            variant="stop",
                            scale=1,
                        )
                    with gr.Group(visible=False) as viewer_bulk_confirm_group:
                        viewer_bulk_confirm_md = gr.Markdown(value="")
                        with gr.Row():
                            viewer_bulk_confirm_btn = gr.Button(
                                "Ja, alle markierten löschen",
                                variant="stop",
                                scale=1,
                            )
                            viewer_bulk_cancel_btn = gr.Button(
                                "Abbrechen",
                                variant="secondary",
                                scale=1,
                            )
                    viewer_bulk_status_md = gr.Markdown(value="")

                with gr.Accordion("Videos im Output-Ordner (.mp4 / .webm)", open=False):
                    viewer_video_select = gr.Dropdown(
                        label="Gespeichertes Video auswählen",
                        choices=[],
                        value=None,
                        allow_custom_value=True,
                    )
                    viewer_video_out = gr.Video(
                        label="Video-Vorschau",
                        height=400,
                        elem_classes=["studio-media-out"],
                    )
                    with gr.Row(elem_classes=["viewer-action-row"]):
                        viewer_video_delete_btn = gr.Button(
                            "🗑 Ausgewähltes Video löschen",
                            variant="stop",
                            scale=1,
                        )
                    with gr.Group(visible=False) as viewer_video_confirm_group:
                        viewer_video_confirm_md = gr.Markdown(value="")
                        with gr.Row():
                            viewer_video_confirm_btn = gr.Button(
                                "Ja, Video endgültig löschen",
                                variant="stop",
                                scale=1,
                            )
                            viewer_video_cancel_btn = gr.Button(
                                "Abbrechen",
                                variant="secondary",
                                scale=1,
                            )
                    viewer_video_status_md = gr.Markdown(value="")

            with gr.Tab("Hilfe & Anleitung"):
                gr.Markdown(value=HELP_GUIDE_MD)

        # --- Scalar setting persistence (via .input / .blur to avoid demo.load feedback loops) ---
        _bind_scalar_setting(qwen_mask_prompt_in, "qwen_mask_prompt", use_blur=True)
        _bind_scalar_setting(qwen_mask_index_in, "qwen_mask_index", use_blur=True)
        _bind_scalar_setting(qwen_mask_blur_in, "qwen_mask_blur")
        _bind_scalar_setting(qwen_mask_grow_in, "qwen_mask_grow")
        _bind_scalar_setting(qwen_prompt_in, "qwen_prompt", use_blur=True)
        _bind_scalar_setting(qwen_realism_in, "qwen_realism")
        _bind_scalar_setting(qwen_denoise_in, "qwen_denoise")
        _bind_scalar_setting(qwen_num_generations_in, "qwen_num_generations")
        _bind_scalar_setting(qwen_lora_1_in, "qwen_lora_1")
        _bind_scalar_setting(qwen_strength_1_in, "qwen_strength_1")
        _bind_scalar_setting(qwen_lora_2_in, "qwen_lora_2")
        _bind_scalar_setting(qwen_strength_2_in, "qwen_strength_2")
        _bind_scalar_setting(qwen_steps_in, "qwen_steps")
        _bind_scalar_setting(qwen_cfg_in, "qwen_cfg")
        _bind_scalar_setting(qwen_seed_in, "qwen_seed", use_blur=True)
        _bind_scalar_setting(qwen_sampler_in, "qwen_sampler")
        _bind_scalar_setting(qwen_scheduler_in, "qwen_scheduler")
        _bind_scalar_setting(qwen_cfg_norm_in, "qwen_cfg_norm")
        _bind_scalar_setting(qwen_neg_prompt_in, "qwen_neg_prompt", use_blur=True)
        _bind_scalar_setting(qwen_resolution_in, "qwen_resolution")
        _bind_scalar_setting(qwen_cache_dtype_in, "qwen_cache_dtype")
        _bind_scalar_setting(h3_prompt_in, "h3_prompt", use_blur=True)
        _bind_scalar_setting(h3_audio_prompt_in, "h3_audio_prompt", use_blur=True)
        _bind_scalar_setting(h3_duration_in, "h3_duration")
        _bind_scalar_setting(h3_resolution_in, "h3_resolution")
        _bind_scalar_setting(h3_aspect_in, "h3_aspect")
        _bind_scalar_setting(h3_seed_in, "h3_seed", use_blur=True)
        _bind_scalar_setting(h3_steps_in, "h3_steps")
        _bind_scalar_setting(h3_sampler_in, "h3_sampler")
        _bind_scalar_setting(h3_scheduler_in, "h3_scheduler")
        _bind_scalar_setting(h3_cfg_in, "h3_cfg")
        _bind_scalar_setting(h3_neg_prompt_in, "h3_neg_prompt", use_blur=True)
        _bind_scalar_setting(h3_two_pass_in, "h3_two_pass")
        _bind_scalar_setting(h3_cond_mode_in, "h3_cond_mode")
        _bind_scalar_setting(h3_pass2_steps_in, "h3_pass2_steps")
        _bind_scalar_setting(h3_pass2_denoise_in, "h3_pass2_denoise")
        _bind_scalar_setting(h3_ref_image_size_in, "h3_ref_image_size")
        _bind_scalar_setting(h3_face_fix_in, "h3_face_fix")
        _bind_scalar_setting(h3_face_restore_in, "h3_face_restore")
        _bind_scalar_setting(h3_face_thresh_in, "h3_face_thresh")
        _bind_scalar_setting(viewer_filter_in, "viewer_filter", use_blur=True)

        # --- Image & Bulk input persistence (never .change!) ---
        qwen_image_in.input(
            fn=_on_qwen_image_input,
            inputs=[qwen_image_in, qwen_mode_in],
            outputs=[qwen_mask_bg_in],
            queue=False,
            show_progress="hidden",
        ).then(
            fn=None,
            inputs=[qwen_mask_bg_in, qwen_mode_in],
            outputs=[],
            js=QWEN_MASK_SET_BG_JS,
            queue=False,
            show_progress="hidden",
        )
        qwen_image_in.clear(
            fn=_on_qwen_image_clear,
            inputs=[],
            outputs=[qwen_mask_bg_in],
            queue=False,
            show_progress="hidden",
        ).then(
            fn=None,
            inputs=[qwen_mask_bg_in, qwen_mode_in],
            outputs=[],
            js=QWEN_MASK_SET_BG_JS,
            queue=False,
            show_progress="hidden",
        )
        qwen_ref_image_in.input(
            fn=lambda img: _SESSION_STORE.save_input_image("qwen_ref_image", img),
            inputs=[qwen_ref_image_in],
            outputs=[],
            queue=False,
            show_progress="hidden",
        )
        qwen_ref_image_in.clear(
            fn=lambda: _SESSION_STORE.save_input_image("qwen_ref_image", None),
            inputs=[],
            outputs=[],
            queue=False,
            show_progress="hidden",
        )
        qwen_mask_override_in.input(
            fn=lambda img: _SESSION_STORE.save_input_image("qwen_mask_override", img),
            inputs=[qwen_mask_override_in],
            outputs=[],
            queue=False,
            show_progress="hidden",
        )
        qwen_mask_override_in.clear(
            fn=lambda: _SESSION_STORE.save_input_image("qwen_mask_override", None),
            inputs=[],
            outputs=[],
            queue=False,
            show_progress="hidden",
        )
        h3_image_in.input(
            fn=lambda img: _SESSION_STORE.save_input_image("h3_image", img),
            inputs=[h3_image_in],
            outputs=[],
            queue=False,
            show_progress="hidden",
        )
        h3_image_in.clear(
            fn=lambda: _SESSION_STORE.save_input_image("h3_image", None),
            inputs=[],
            outputs=[],
            queue=False,
            show_progress="hidden",
        )
        h3_last_image_in.input(
            fn=lambda img: _SESSION_STORE.save_input_image("h3_last_image", img),
            inputs=[h3_last_image_in],
            outputs=[],
            queue=False,
            show_progress="hidden",
        )
        h3_last_image_in.clear(
            fn=lambda: _SESSION_STORE.save_input_image("h3_last_image", None),
            inputs=[],
            outputs=[],
            queue=False,
            show_progress="hidden",
        )
        h3_ref_image_in.input(
            fn=lambda img: _SESSION_STORE.save_input_image("h3_ref_image", img),
            inputs=[h3_ref_image_in],
            outputs=[],
            queue=False,
            show_progress="hidden",
        )
        h3_ref_image_in.clear(
            fn=lambda: _SESSION_STORE.save_input_image("h3_ref_image", None),
            inputs=[],
            outputs=[],
            queue=False,
            show_progress="hidden",
        )
        qwen_bulk_images_in.upload(
            fn=_on_bulk_upload,
            inputs=[qwen_bulk_images_in],
            outputs=[],
            queue=False,
            show_progress="hidden",
        )
        qwen_bulk_images_in.clear(
            fn=_on_bulk_clear,
            inputs=[],
            outputs=[],
            queue=False,
            show_progress="hidden",
        )
        if hasattr(qwen_bulk_images_in, "delete"):
            qwen_bulk_images_in.delete(
                fn=_on_bulk_upload,
                inputs=[qwen_bulk_images_in],
                outputs=[],
                queue=False,
                show_progress="hidden",
            )

        # --- Model / Mode / UNET / Audio controls (strictly .input, never .change!) ---
        model_select.input(
            fn=on_model_change,
            inputs=[model_select, active_model_state, qwen_mode_in],
            outputs=[
                qwen_panel,
                h3_panel,
                latest_result_out,
                result_out,
                qwen_mask_preview_out,
                send_to_video_btn,
                video_out,
                h3_apply_face_fix_btn,
                active_model_state,
                status_out,
            ],
            queue=False,
        )
        interrupt_all_btn.click(
            fn=request_cancel,
            inputs=[],
            outputs=[status_out],
            queue=False,
        )
        free_vram_btn.click(
            fn=on_manual_free_vram,
            inputs=[],
            outputs=[status_out],
            queue=False,
        )
        qwen_unet_in.input(
            fn=on_qwen_unet_change,
            inputs=[qwen_unet_in],
            outputs=[status_out],
            queue=False,
        )
        qwen_refresh_btn.click(
            fn=refresh_qwen_loras,
            inputs=[qwen_lora_1_in, qwen_lora_2_in],
            outputs=[qwen_lora_1_in, qwen_lora_2_in],
            queue=False,
        )
        h3_variant_in.input(
            fn=_on_h3_variant_input_and_persist,
            inputs=[h3_variant_in],
            outputs=[
                h3_steps_in,
                h3_sampler_in,
                h3_scheduler_in,
                h3_pass2_steps_in,
                status_out,
            ],
            queue=False,
        )
        h3_audio_enabled_in.input(
            fn=_on_h3_audio_input_and_persist,
            inputs=[h3_audio_enabled_in],
            outputs=[h3_audio_prompt_in, h3_run_btn],
            queue=False,
        )

        # --- Qwen presets & turbo ---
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
            qwen_unet_in,
            qwen_prompt_in,
            qwen_cache_dtype_in,
            qwen_num_generations_in,
            qwen_denoise_in,
            qwen_turbo_in,
            status_out,
        ]
        qwen_turbo_in.input(
            fn=_toggle_qwen_turbo_and_persist,
            inputs=[qwen_turbo_in],
            outputs=[
                qwen_lora_2_in,
                qwen_strength_2_in,
                qwen_steps_in,
                qwen_cfg_in,
                qwen_sampler_in,
                qwen_scheduler_in,
                status_out,
            ],
            queue=False,
        )
        qwen_preset_turbo_btn.click(
            fn=lambda d: _apply_qwen_preset_and_persist("turbo", d),
            inputs=[qwen_denoise_in],
            outputs=qwen_preset_outputs,
            queue=False,
        )
        qwen_preset_turbonu_btn.click(
            fn=lambda d: _apply_qwen_preset_and_persist("turbonu", d),
            inputs=[qwen_denoise_in],
            outputs=qwen_preset_outputs,
            queue=False,
        )
        qwen_preset_nacktscanner_btn.click(
            fn=lambda d: _apply_qwen_preset_and_persist("nacktscanner", d),
            inputs=[qwen_denoise_in],
            outputs=qwen_preset_outputs,
            queue=False,
        )
        qwen_preset_nacktscanner_quality_btn.click(
            fn=lambda d: _apply_qwen_preset_and_persist("nacktscanner_quality", d),
            inputs=[qwen_denoise_in],
            outputs=qwen_preset_outputs,
            queue=False,
        )
        qwen_preset_breast_sag_btn.click(
            fn=lambda d: _apply_qwen_preset_and_persist("quality_breast_more_real_sag", d),
            inputs=[qwen_denoise_in],
            outputs=qwen_preset_outputs,
            queue=False,
        )
        qwen_preset_transbikini_btn.click(
            fn=lambda d: _apply_qwen_preset_and_persist("transbikini", d),
            inputs=[qwen_denoise_in],
            outputs=qwen_preset_outputs,
            queue=False,
        )
        qwen_preset_quality_btn.click(
            fn=lambda d: _apply_qwen_preset_and_persist("quality", d),
            inputs=[qwen_denoise_in],
            outputs=qwen_preset_outputs,
            queue=False,
        )

        # --- Qwen mode switch & mask editor sync/restore ---
        qwen_mode_in.input(
            fn=on_qwen_mode_change,
            inputs=[qwen_mode_in],
            outputs=[
                qwen_image_in,
                qwen_bulk_accordion,
                qwen_inpaint_prompt_group,
                qwen_inpaint_manual_group,
                qwen_inpaint_controls_group,
                qwen_mask_preview_out,
            ],
            queue=False,
        ).then(
            fn=_on_qwen_mode_editor_restore,
            inputs=[qwen_mode_in],
            outputs=[qwen_mask_bg_in, qwen_mask_restore_in],
            queue=False,
            show_progress="hidden",
        ).then(
            fn=None,
            inputs=[qwen_mask_bg_in, qwen_mask_restore_in, qwen_mode_in],
            outputs=[],
            js=QWEN_MASK_RESTORE_JS,
            queue=False,
            show_progress="hidden",
        )
        qwen_editor_load_btn.click(
            fn=_on_qwen_editor_reload,
            inputs=[qwen_image_in, qwen_mode_in],
            outputs=[qwen_mask_bg_in],
            queue=False,
        ).then(
            fn=None,
            inputs=[qwen_mask_bg_in, qwen_mode_in],
            outputs=[],
            js=QWEN_MASK_SET_BG_JS,
            queue=False,
        )
        qwen_mask_sync_btn.click(
            fn=None,
            inputs=[],
            outputs=[qwen_mask_data_in],
            js=QWEN_MASK_EXPORT_JS,
            queue=False,
            show_progress="hidden",
        ).then(
            fn=_on_sync_painted_mask,
            inputs=[qwen_mask_data_in],
            outputs=[],
            queue=False,
            show_progress="hidden",
        )

        # --- Decoupled background jobs ---
        qwen_preview_mask_btn.click(
            fn=_on_start_qwen_mask_preview,
            inputs=[
                qwen_image_in,
                qwen_bulk_images_in,
                qwen_mask_prompt_in,
                qwen_mask_index_in,
                qwen_mask_blur_in,
                qwen_mask_grow_in,
            ],
            outputs=[progress_html_out, status_out, client_sync_state],
            queue=False,
        )
        qwen_run_btn.click(
            fn=None,
            inputs=[],
            outputs=[qwen_mask_data_in],
            js=QWEN_MASK_EXPORT_JS,
            queue=False,
            show_progress="hidden",
        ).then(
            fn=_on_start_qwen_edit,
            inputs=[
                qwen_unet_in,
                qwen_realism_in,
                qwen_mode_in,
                qwen_image_in,
                qwen_bulk_images_in,
                qwen_mask_data_in,
                qwen_mask_override_in,
                qwen_mask_prompt_in,
                qwen_mask_index_in,
                qwen_mask_blur_in,
                qwen_mask_grow_in,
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
                qwen_denoise_in,
                qwen_seed_in,
                qwen_num_generations_in,
                qwen_resolution_in,
                qwen_cache_dtype_in,
            ],
            outputs=[progress_html_out, status_out, client_sync_state],
            queue=False,
        )
        qwen_cancel_btn.click(
            fn=request_cancel,
            inputs=[],
            outputs=[status_out],
            queue=False,
        )
        send_to_video_btn.click(
            fn=send_qwen_image_to_video,
            inputs=[last_qwen_image_state],
            outputs=[
                model_select,
                h3_image_in,
                qwen_panel,
                h3_panel,
                latest_result_out,
                result_out,
                qwen_mask_preview_out,
                send_to_video_btn,
                video_out,
                h3_apply_face_fix_btn,
                active_model_state,
                status_out,
            ],
            queue=False,
        )
        h3_enhance_btn.click(
            fn=_on_start_h3_enhance,
            inputs=[
                h3_image_in,
                h3_last_image_in,
                h3_prompt_in,
                h3_audio_prompt_in,
                h3_duration_in,
                h3_audio_enabled_in,
            ],
            outputs=[progress_html_out, status_out, client_sync_state],
            queue=False,
        )
        h3_run_btn.click(
            fn=_on_start_h3_i2v,
            inputs=[
                h3_image_in,
                h3_last_image_in,
                h3_prompt_in,
                h3_audio_prompt_in,
                h3_neg_prompt_in,
                h3_variant_in,
                h3_audio_enabled_in,
                h3_duration_in,
                h3_resolution_in,
                h3_aspect_in,
                h3_steps_in,
                h3_cfg_in,
                h3_sampler_in,
                h3_scheduler_in,
                h3_seed_in,
                h3_ref_image_in,
                h3_cond_mode_in,
                h3_two_pass_in,
                h3_pass2_steps_in,
                h3_pass2_denoise_in,
                h3_ref_image_size_in,
                h3_face_fix_in,
                h3_face_restore_in,
                h3_face_thresh_in,
            ],
            outputs=[progress_html_out, status_out, client_sync_state],
            queue=False,
        )
        h3_apply_face_fix_btn.click(
            fn=_on_start_h3_face_fix,
            inputs=[
                h3_image_in,
                h3_ref_image_in,
                h3_face_restore_in,
                h3_face_thresh_in,
            ],
            outputs=[progress_html_out, status_out, client_sync_state],
            queue=False,
        )
        h3_cancel_btn.click(
            fn=request_cancel,
            inputs=[],
            outputs=[status_out],
            queue=False,
        )

        studio_sync_outputs = [
            latest_result_out,
            result_out,
            qwen_mask_preview_out,
            qwen_bulk_zip_out,
            video_out,
            progress_html_out,
            status_out,
            h3_prompt_in,
            h3_audio_prompt_in,
            client_sync_state,
        ]
        studio_sync_timer.tick(
            fn=on_studio_sync_tick,
            inputs=[client_sync_state],
            outputs=studio_sync_outputs,
            queue=False,
            show_progress="hidden",
        )

        # --- Full session load / reset wiring ---
        studio_load_outputs = [
            model_select,
            active_model_state,
            qwen_panel,
            h3_panel,
            latest_result_out,
            result_out,
            qwen_mask_preview_out,
            send_to_video_btn,
            video_out,
            qwen_bulk_zip_out,
            progress_html_out,
            status_out,
            qwen_mode_in,
            qwen_bulk_accordion,
            qwen_inpaint_prompt_group,
            qwen_inpaint_manual_group,
            qwen_inpaint_controls_group,
            qwen_image_in,
            qwen_bulk_images_in,
            qwen_ref_image_in,
            qwen_mask_override_in,
            qwen_mask_bg_in,
            qwen_mask_restore_in,
            qwen_mask_prompt_in,
            qwen_mask_index_in,
            qwen_mask_blur_in,
            qwen_mask_grow_in,
            qwen_prompt_in,
            qwen_unet_in,
            qwen_realism_in,
            qwen_turbo_in,
            qwen_denoise_in,
            qwen_num_generations_in,
            qwen_lora_1_in,
            qwen_strength_1_in,
            qwen_lora_2_in,
            qwen_strength_2_in,
            qwen_steps_in,
            qwen_cfg_in,
            qwen_seed_in,
            qwen_sampler_in,
            qwen_scheduler_in,
            qwen_cfg_norm_in,
            qwen_neg_prompt_in,
            qwen_resolution_in,
            qwen_cache_dtype_in,
            h3_variant_in,
            h3_audio_enabled_in,
            h3_audio_prompt_in,
            h3_run_btn,
            h3_image_in,
            h3_last_image_in,
            h3_prompt_in,
            h3_duration_in,
            h3_resolution_in,
            h3_aspect_in,
            h3_seed_in,
            h3_steps_in,
            h3_sampler_in,
            h3_scheduler_in,
            h3_cfg_in,
            h3_neg_prompt_in,
            h3_two_pass_in,
            h3_cond_mode_in,
            h3_ref_image_in,
            h3_pass2_steps_in,
            h3_pass2_denoise_in,
            h3_ref_image_size_in,
            h3_face_fix_in,
            h3_face_restore_in,
            h3_face_thresh_in,
            h3_apply_face_fix_btn,
            viewer_filter_in,
            viewer_limit_in,
            viewer_autorefresh_in,
            viewer_timer,
            client_sync_state,
        ]
        demo.load(
            fn=on_studio_load,
            inputs=[],
            outputs=studio_load_outputs,
            queue=False,
            show_progress="hidden",
        ).then(
            fn=None,
            inputs=[qwen_mask_bg_in, qwen_mask_restore_in, qwen_mode_in],
            outputs=[],
            js=QWEN_MASK_RESTORE_JS,
            queue=False,
            show_progress="hidden",
        )
        reset_session_btn.click(
            fn=on_reset_session,
            inputs=[],
            outputs=studio_load_outputs,
            queue=False,
        ).then(
            fn=None,
            inputs=[qwen_mask_bg_in, qwen_mask_restore_in, qwen_mode_in],
            outputs=[],
            js=QWEN_MASK_RESTORE_JS,
            queue=False,
            show_progress="hidden",
        )

        # --- Output-Viewer wiring ---
        viewer_outputs = [
            viewer_gallery_out,
            viewer_paths_state,
            viewer_info_md,
            viewer_video_select,
            viewer_sig_state,
            viewer_selected_path_state,
            viewer_src_img,
            viewer_payload_box,
            viewer_selected_meta_md,
            viewer_bulk_select_in,
        ]
        viewer_inputs = [
            viewer_filter_in,
            viewer_limit_in,
            viewer_sig_state,
            viewer_video_select,
            viewer_selected_path_state,
            viewer_direct_delete_in,
            viewer_bulk_select_in,
        ]
        viewer_select_outputs = [
            viewer_selected_path_state,
            viewer_src_img,
            viewer_payload_box,
            viewer_selected_meta_md,
            viewer_pending_delete_state,
            viewer_delete_confirm_group,
            viewer_delete_confirm_md,
        ]
        viewer_delete_outputs = [
            *viewer_outputs,
            viewer_pending_delete_state,
            viewer_delete_confirm_group,
            viewer_delete_confirm_md,
        ]
        viewer_bulk_delete_outputs = [
            *viewer_outputs,
            viewer_bulk_confirm_group,
            viewer_bulk_confirm_md,
            viewer_bulk_status_md,
        ]
        viewer_video_delete_outputs = [
            viewer_video_select,
            viewer_video_out,
            viewer_info_md,
            viewer_sig_state,
            viewer_video_confirm_group,
            viewer_video_confirm_md,
            viewer_video_status_md,
        ]

        demo.load(
            fn=None,
            inputs=[],
            outputs=[],
            js=OUTPUT_VIEWER_INIT_JS,
            queue=False,
        )
        demo.load(
            fn=_on_viewer_load_refresh,
            inputs=[
                viewer_sig_state,
                viewer_video_select,
                viewer_selected_path_state,
                viewer_direct_delete_in,
                viewer_bulk_select_in,
            ],
            outputs=viewer_outputs,
            queue=False,
        ).then(
            fn=None,
            inputs=[viewer_src_img, viewer_payload_box],
            outputs=[],
            js=OUTPUT_VIEWER_SYNC_JS,
            queue=False,
            show_progress="hidden",
        )
        demo.load(
            fn=None,
            inputs=[],
            outputs=[],
            js=QWEN_MASK_PAINTER_INIT_JS,
            queue=False,
        )
        demo.load(
            fn=None,
            inputs=[],
            outputs=[],
            js=STUDIO_WAKELOCK_INIT_JS,
            queue=False,
        )
        viewer_timer.tick(
            fn=on_viewer_timer_tick,
            inputs=viewer_inputs,
            outputs=viewer_outputs,
            queue=False,
            show_progress="hidden",
        ).then(
            fn=None,
            inputs=[viewer_src_img, viewer_payload_box],
            outputs=[],
            js=OUTPUT_VIEWER_SYNC_JS,
            queue=False,
            show_progress="hidden",
        )
        viewer_refresh_btn.click(
            fn=on_viewer_manual_refresh,
            inputs=viewer_inputs,
            outputs=viewer_outputs,
            queue=False,
        ).then(
            fn=None,
            inputs=[viewer_src_img, viewer_payload_box],
            outputs=[],
            js=OUTPUT_VIEWER_SYNC_JS,
            queue=False,
            show_progress="hidden",
        )
        viewer_filter_in.submit(
            fn=on_viewer_manual_refresh,
            inputs=viewer_inputs,
            outputs=viewer_outputs,
            queue=False,
        ).then(
            fn=None,
            inputs=[viewer_src_img, viewer_payload_box],
            outputs=[],
            js=OUTPUT_VIEWER_SYNC_JS,
            queue=False,
            show_progress="hidden",
        )
        viewer_limit_in.input(
            fn=lambda lim: _persist_setting("viewer_limit", lim),
            inputs=[viewer_limit_in],
            outputs=[],
            queue=False,
            show_progress="hidden",
        ).then(
            fn=on_viewer_manual_refresh,
            inputs=viewer_inputs,
            outputs=viewer_outputs,
            queue=False,
        ).then(
            fn=None,
            inputs=[viewer_src_img, viewer_payload_box],
            outputs=[],
            js=OUTPUT_VIEWER_SYNC_JS,
            queue=False,
            show_progress="hidden",
        )
        viewer_autorefresh_in.input(
            fn=_on_viewer_autorefresh_input,
            inputs=[viewer_autorefresh_in],
            outputs=[viewer_timer],
            queue=False,
        )
        viewer_direct_delete_in.input(
            fn=None,
            inputs=[viewer_direct_delete_in],
            outputs=[],
            js=OUTPUT_VIEWER_SET_DIRECT_DELETE_JS,
            queue=False,
            show_progress="hidden",
        )
        viewer_gallery_out.select(
            fn=on_select_output_image,
            inputs=[viewer_paths_state, viewer_direct_delete_in],
            outputs=viewer_select_outputs,
            queue=False,
        ).then(
            fn=None,
            inputs=[viewer_src_img, viewer_payload_box],
            outputs=[],
            js=OUTPUT_VIEWER_SYNC_JS,
            queue=False,
            show_progress="hidden",
        )
        viewer_prev_btn.click(
            fn=lambda paths, cur, dd: on_step_output_image(paths, cur, dd, -1),
            inputs=[viewer_paths_state, viewer_selected_path_state, viewer_direct_delete_in],
            outputs=viewer_select_outputs,
            queue=False,
        ).then(
            fn=None,
            inputs=[viewer_src_img, viewer_payload_box],
            outputs=[],
            js=OUTPUT_VIEWER_SYNC_JS,
            queue=False,
            show_progress="hidden",
        )
        viewer_next_btn.click(
            fn=lambda paths, cur, dd: on_step_output_image(paths, cur, dd, 1),
            inputs=[viewer_paths_state, viewer_selected_path_state, viewer_direct_delete_in],
            outputs=viewer_select_outputs,
            queue=False,
        ).then(
            fn=None,
            inputs=[viewer_src_img, viewer_payload_box],
            outputs=[],
            js=OUTPUT_VIEWER_SYNC_JS,
            queue=False,
            show_progress="hidden",
        )
        viewer_delete_btn.click(
            fn=on_request_delete_selected_image,
            inputs=[
                viewer_selected_path_state,
                viewer_paths_state,
                viewer_filter_in,
                viewer_limit_in,
                viewer_sig_state,
                viewer_video_select,
                viewer_direct_delete_in,
                viewer_bulk_select_in,
            ],
            outputs=viewer_delete_outputs,
            queue=False,
        ).then(
            fn=None,
            inputs=[viewer_src_img, viewer_payload_box],
            outputs=[],
            js=OUTPUT_VIEWER_SYNC_JS,
            queue=False,
            show_progress="hidden",
        )
        viewer_delete_confirm_btn.click(
            fn=on_confirm_delete_selected_image,
            inputs=[
                viewer_pending_delete_state,
                viewer_paths_state,
                viewer_filter_in,
                viewer_limit_in,
                viewer_sig_state,
                viewer_video_select,
                viewer_direct_delete_in,
                viewer_bulk_select_in,
            ],
            outputs=viewer_delete_outputs,
            queue=False,
        ).then(
            fn=None,
            inputs=[viewer_src_img, viewer_payload_box],
            outputs=[],
            js=OUTPUT_VIEWER_SYNC_JS,
            queue=False,
            show_progress="hidden",
        )
        viewer_delete_exec_btn.click(
            fn=on_exec_delete_selected_image,
            inputs=[
                viewer_selected_path_state,
                viewer_paths_state,
                viewer_filter_in,
                viewer_limit_in,
                viewer_sig_state,
                viewer_video_select,
                viewer_direct_delete_in,
                viewer_bulk_select_in,
            ],
            outputs=viewer_delete_outputs,
            queue=False,
        ).then(
            fn=None,
            inputs=[viewer_src_img, viewer_payload_box],
            outputs=[],
            js=OUTPUT_VIEWER_SYNC_JS,
            queue=False,
            show_progress="hidden",
        )
        viewer_delete_cancel_btn.click(
            fn=on_cancel_delete_selected_image,
            inputs=[],
            outputs=[
                viewer_pending_delete_state,
                viewer_delete_confirm_group,
                viewer_delete_confirm_md,
            ],
            queue=False,
        )
        viewer_bulk_select_all_btn.click(
            fn=on_bulk_select_all_output_images,
            inputs=[viewer_paths_state],
            outputs=[
                viewer_bulk_select_in,
                viewer_bulk_confirm_group,
                viewer_bulk_confirm_md,
                viewer_bulk_status_md,
            ],
            queue=False,
        )
        viewer_bulk_clear_btn.click(
            fn=on_bulk_clear_output_images,
            inputs=[],
            outputs=[
                viewer_bulk_select_in,
                viewer_bulk_confirm_group,
                viewer_bulk_confirm_md,
                viewer_bulk_status_md,
            ],
            queue=False,
        )
        viewer_bulk_delete_btn.click(
            fn=on_request_bulk_delete_output_images,
            inputs=[
                viewer_bulk_select_in,
                viewer_filter_in,
                viewer_limit_in,
                viewer_sig_state,
                viewer_video_select,
                viewer_selected_path_state,
                viewer_direct_delete_in,
            ],
            outputs=viewer_bulk_delete_outputs,
            queue=False,
        ).then(
            fn=None,
            inputs=[viewer_src_img, viewer_payload_box],
            outputs=[],
            js=OUTPUT_VIEWER_SYNC_JS,
            queue=False,
            show_progress="hidden",
        )
        viewer_bulk_confirm_btn.click(
            fn=on_confirm_bulk_delete_output_images,
            inputs=[
                viewer_bulk_select_in,
                viewer_filter_in,
                viewer_limit_in,
                viewer_sig_state,
                viewer_video_select,
                viewer_selected_path_state,
                viewer_direct_delete_in,
            ],
            outputs=viewer_bulk_delete_outputs,
            queue=False,
        ).then(
            fn=None,
            inputs=[viewer_src_img, viewer_payload_box],
            outputs=[],
            js=OUTPUT_VIEWER_SYNC_JS,
            queue=False,
            show_progress="hidden",
        )
        viewer_bulk_cancel_btn.click(
            fn=on_cancel_bulk_delete_output_images,
            inputs=[],
            outputs=[
                viewer_bulk_confirm_group,
                viewer_bulk_confirm_md,
                viewer_bulk_status_md,
            ],
            queue=False,
        )
        viewer_video_select.change(
            fn=on_select_output_video,
            inputs=[viewer_video_select],
            outputs=[viewer_video_out],
            queue=False,
        )
        viewer_video_delete_btn.click(
            fn=on_request_delete_output_video,
            inputs=[
                viewer_video_select,
                viewer_filter_in,
                viewer_limit_in,
                viewer_direct_delete_in,
            ],
            outputs=viewer_video_delete_outputs,
            queue=False,
        )
        viewer_video_confirm_btn.click(
            fn=on_confirm_delete_output_video,
            inputs=[
                viewer_video_select,
                viewer_filter_in,
                viewer_limit_in,
            ],
            outputs=viewer_video_delete_outputs,
            queue=False,
        )
        viewer_video_cancel_btn.click(
            fn=on_cancel_delete_output_video,
            inputs=[],
            outputs=[
                viewer_video_confirm_group,
                viewer_video_confirm_md,
                viewer_video_status_md,
            ],
            queue=False,
        )
        viewer_zip_btn.click(
            fn=build_viewer_zip,
            inputs=[viewer_paths_state],
            outputs=[viewer_zip_out, viewer_selected_meta_md],
            queue=False,
        )

    return demo


if __name__ == "__main__":
    UI_STATE_DIR.mkdir(parents=True, exist_ok=True)
    app = build_ui()
    launch_kwargs: dict[str, Any] = {
        "server_name": GRADIO_HOST,
        "server_port": GRADIO_PORT,
        "allowed_paths": [str(OUTPUT_DIR), str(UI_STATE_DIR)],
    }
    if _launch_accepts_css():
        launch_kwargs["css"] = CUSTOM_CSS
    app.launch(**launch_kwargs)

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
#qwen-mask-painter-host { padding: 0 !important; min-height: 0 !important; }
html.qmp-fs-open, body.qmp-fs-open { overflow: hidden !important; }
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
.qmp-stage { position: relative; width: 100%; height: 560px; border-radius: 8px; overflow: hidden;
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
"""

_QWEN_MASK_PAINTER_BOOTSTRAP = """
(() => {
  if (window.__qwenMaskPainter) { window.__qwenMaskPainter.attach(); return; }
  const HOST_ID = __QMP_HOST_ID__;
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
    fit: { x: 0, y: 0, s: 1, baseS: 1, dpr: 1, w: 1, h: 1 } };

  function findHost() {
    let h = document.getElementById(HOST_ID);
    if (!h) { const ga = document.querySelector("gradio-app"); if (ga && ga.shadowRoot) h = ga.shadowRoot.getElementById(HOST_ID); }
    return h;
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
    hint.textContent = "Vollbild-Maskeneditor · Esc beendet · Mausrad / + − zoomt · Rechtsklick, Leertaste+Ziehen oder ✋ verschiebt";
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
  function onDown(e) {
    if (!S.bg || !S.mctx) return;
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
    if (S.panning && e.pointerId === S.pointerId) {
      S.panning = false; S.panStart = null;
      try { S.view.releasePointerCapture(e.pointerId); } catch (_) {}
      syncCursor();
      requestRender();
      return;
    }
    if (S.drawing && e.pointerId === S.pointerId) {
      S.drawing = false; S.last = null;
      try { S.view.releasePointerCapture(e.pointerId); } catch (_) {}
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
    else if (a === "undo") { const d = S.undo.pop(); if (d && S.mctx) S.mctx.putImageData(d, 0, 0); requestRender(); }
    else if (a === "clear") { if (S.mctx) { pushUndo(); S.mctx.clearRect(0, 0, S.mask.width, S.mask.height); } requestRender(); }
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
  function setBackground(dataUrl) {
    attach();
    S.zoom = 1; S.panX = 0; S.panY = 0;
    syncZoomLabel();
    if (!dataUrl) {
      S.bg = null; S.mask = null; S.mctx = null; S.tint = null; S.tctx = null; S.undo = [];
      requestRender();
      return;
    }
    const img = new Image();
    img.onload = () => {
      const w = img.naturalWidth, h = img.naturalHeight;
      const bg = document.createElement("canvas"); bg.width = w; bg.height = h;
      bg.getContext("2d").drawImage(img, 0, 0);
      const mask = document.createElement("canvas"); mask.width = w; mask.height = h;
      const tint = document.createElement("canvas"); tint.width = w; tint.height = h;
      S.bg = bg; S.mask = mask; S.mctx = mask.getContext("2d", { willReadFrequently: true });
      S.tint = tint; S.tctx = tint.getContext("2d"); S.undo = [];
      attach(); requestRender();
    };
    img.onerror = () => console.error("[qwen-mask-painter] Hintergrundbild konnte nicht geladen werden.");
    img.src = dataUrl;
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
).replace("__QMP_HOST_ID__", json.dumps(QWEN_MASK_PAINTER_HOST_ID)).strip()

QWEN_MASK_PAINTER_INIT_JS = "() => {\n" + _QWEN_MASK_PAINTER_BOOTSTRAP + "\n}"
QWEN_MASK_SET_BG_JS = (
    "(bg, mode) => {\n" + _QWEN_MASK_PAINTER_BOOTSTRAP + "\n"
    "  if (mode !== " + json.dumps(QWEN_MODE_INPAINT_MANUAL) + ") { return; }\n"
    "  window.__qwenMaskPainter.setBackground(bg || \"\");\n}"
)
QWEN_MASK_EXPORT_JS = (
    "() => {\n" + _QWEN_MASK_PAINTER_BOOTSTRAP + "\n"
    "  return window.__qwenMaskPainter ? window.__qwenMaskPainter.exportMask() : \"\";\n}"
)
QWEN_MASK_PAINTER_HTML = '<div class="qmp-mount"></div>'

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
- **🎬 Qualität (ohne Turbo):** Nutzt `10Eros_Max_raw_v1.0_ref2va_int8` ohne Turbo-Verschmelzung. Standard: `20 Steps`, `res_multistep / simple`, `CFG 1.0`. Deutlich langsamer, liefert aber sauberere Bewegung und besseren nativen H3-Ton.
- **🔊 Tonspur umschaltbar:** Über die Checkbox `🔊 Nativen H3-Ton (Audio) generieren` lässt sich die Tonspur komplett ausschalten (stummes MP4, überspringt Audio-VAE).
- **✨ Prompt verbessern (KI):** Analysiert auf Wunsch das Startbild (und optional Endbild) lokal mit `Huihui-Qwen3-VL-4B-abliterated` und formuliert aus kurzen Stichworten einen detaillierten englischen MiniMax-H3-Video- und Audio-Prompt.
- **Dauer & Auflösung:** `24 FPS` auf dem H3-Blockraster (`17k + 5` Frames, z. B. `5 s → 124 Frames`, bis `15 s`), `480p` oder `720p` (Seitenverhältnis wählbar, Vielfache von `32`, max. `768×1344` px).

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
| **Jetzt aktualisieren** | Tab Output-Viewer | Liest `/workspace/output` sofort neu ein (unabhängig vom 5-Sekunden-Timer). |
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
H3_DEFAULT_TEXT_ENCODER = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
H3_DEFAULT_VIDEO_VAE = "minimax_h3_video_vae_fp16.safetensors"
H3_DEFAULT_AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
H3_ENHANCER_MODEL_ID = os.environ.get(
    "H3_ENHANCER_MODEL_ID", "huihui-ai/Huihui-Qwen3-VL-4B-Instruct-abliterated"
)
H3_ENHANCER_MAX_SIDE = 768

H3_RUN_LABEL_WITH_AUDIO = "▶ Video + Ton generieren (MiniMax H3 · 10Eros-Max)"
H3_RUN_LABEL_NO_AUDIO = "▶ Video (ohne Ton) generieren (MiniMax H3 · 10Eros-Max)"

H3_VARIANT_TURBO = "⚡ Turbo (10Eros-Max v1.0 Hybrid · 8 Steps · schnell)"
H3_VARIANT_QUALITY = "🎬 Qualität (10Eros-Max v1.0 raw · ohne Turbo · 20 Steps · langsamer, besserer Ton)"

H3_TURBO_STEPS = 8
H3_TURBO_SAMPLER = "euler"
H3_TURBO_SCHEDULER = "simple"

H3_QUALITY_STEPS = 20
H3_QUALITY_SAMPLER = "res_multistep"
H3_QUALITY_SCHEDULER = "simple"

H3_DEFAULT_CFG = 1.0
H3_FPS = 24
H3_CANVAS_MULTIPLE = 32
H3_MAX_PIXELS = 768 * 1344

H3_SAMPLER_CHOICES = ["euler", "lcm", "res_multistep", "er_sde"]
H3_SCHEDULER_CHOICES = ["simple", "sgm_uniform", "beta"]

H3_RES_480P = "480p (schnell, ~0.4 MP)"
H3_RES_720P = "720p (scharf, langsam)"
H3_RES_CHOICES = [H3_RES_480P, H3_RES_720P]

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
    H3_NODE_CLIP: "Qwen3-VL-32B Text-Encoder laden",
    H3_NODE_VIDEO_VAE: "H3 Video-VAE laden",
    H3_NODE_AUDIO_VAE: "H3 Audio-VAE laden",
    H3_NODE_FIRST_FRAME: "Startbild laden",
    H3_NODE_LAST_FRAME: "Endbild laden",
    H3_NODE_I2V: "MiniMax H3 Conditioning & Latent",
    H3_NODE_NEG_PROMPT: "Negativ-Prompt enkodieren",
    H3_NODE_GUIDER: "Guider vorbereiten",
    H3_NODE_NOISE: "Noise-Seed setzen",
    H3_NODE_SAMPLER_SELECT: "Sampler wählen",
    H3_NODE_SCHEDULER: "Scheduler berechnen",
    H3_NODE_SAMPLER: "Sampling (MiniMax H3)",
    H3_NODE_VAE_DECODE: "Video-VAE Decode",
    H3_NODE_VAE_DECODE_AUDIO: "Audio-VAE Decode",
    H3_NODE_CREATE_VIDEO: "Video + Stereo-Ton muxen",
    H3_NODE_SAVE_VIDEO: "MP4-Export (H.264 + Ton)",
}

_CANCEL_LOCK = threading.Lock()
_CANCEL_EVENTS: dict[str, threading.Event] = {}
_BACKEND_LOCK = threading.Lock()
_LAST_ACTIVE_BACKEND: str | None = None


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
    session_id: str | None, comfyui_url: str = COMFYUI_URL
) -> str:
    """Immediately interrupt the active ComfyUI job and stop any running batch series."""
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


def on_model_change(
    selected_model: str,
    prev_model: str | None = None,
    qwen_mode: str = QWEN_MODE_STANDARD,
) -> tuple[Any, Any, Any, Any, Any, Any, Any, str, str]:
    """Switch visible UI panels between Qwen-Image-2.1 and MiniMax H3 with smart VRAM free."""
    is_h3 = selected_model == MODEL_H3
    show_mask_preview = (not is_h3) and (qwen_mode != QWEN_MODE_STANDARD)

    prev_family = _model_family(prev_model or MODEL_QWEN)
    next_family = _model_family(selected_model)

    if prev_family != next_family:
        ok, free_msg = free_comfyui_vram()
        prefix = "Modell gewechselt" if ok else "Modell gewechselt (VRAM-Unload Warnung)"
        status = f"{prefix}: {selected_model}\n{free_msg}"
    else:
        status = f"Aktives Modell: {selected_model}"

    return (
        gr.update(visible=not is_h3),
        gr.update(visible=is_h3),
        gr.update(visible=not is_h3),
        gr.update(visible=not is_h3),
        gr.update(visible=show_mask_preview),
        gr.update(visible=not is_h3),
        gr.update(visible=is_h3),
        selected_model,
        status,
    )


def on_qwen_mode_change(mode: str) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Switch Qwen-Image-2.1 input/masking controls across Standard, Prompt-Inpaint, and Manual-Inpaint."""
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
    last_qwen_img: Image.Image | None,
) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any, Any, Any, str]:
    """Transfer the last generated Qwen image to MiniMax H3 start image and switch mode."""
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
            gr.update(),
            "Kein Qwen-Bild vorhanden – bitte zuerst ein Bild mit Qwen-Image-2.1 generieren.",
        )
    ok, free_msg = free_comfyui_vram()
    prefix = "Bild übernommen → MiniMax H3" if ok else "Bild übernommen (VRAM-Warnung)"
    status = f"{prefix}\n{free_msg}\nJetzt Video- & Audio-Prompt eingeben und 'Video + Ton generieren' klicken."
    return (
        gr.update(value=MODEL_H3),
        gr.update(value=last_qwen_img.convert("RGB")),
        gr.update(visible=False),
        gr.update(visible=True),
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=False),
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


def compute_h3_dimensions(
    image: Image.Image | None,
    resolution_preset: str,
    aspect_preset: str,
) -> tuple[int, int]:
    """Compute (width, height) divisible by 32 within MiniMax H3 canvas limits."""
    if aspect_preset == H3_ASPECT_9_16:
        ratio = 9.0 / 16.0
    elif aspect_preset == H3_ASPECT_1_1:
        ratio = 1.0
    elif aspect_preset == H3_ASPECT_16_9:
        ratio = 16.0 / 9.0
    elif image is not None and image.size[0] > 0 and image.size[1] > 0:
        ratio = image.size[0] / image.size[1]
    else:
        ratio = 16.0 / 9.0

    short_edge = 720 if resolution_preset == H3_RES_720P else 480
    if ratio >= 1.0:
        w, h = short_edge * ratio, float(short_edge)
    else:
        w, h = float(short_edge), short_edge / ratio

    if w * h > H3_MAX_PIXELS:
        scale = math.sqrt(H3_MAX_PIXELS / (w * h))
        w *= scale
        h *= scale

    def _round_mult(val: float) -> int:
        rounded = int(round(val / H3_CANVAS_MULTIPLE) * H3_CANVAS_MULTIPLE)
        return max(256, min(1344, rounded))

    return _round_mult(w), _round_mult(h)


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
) -> dict[str, Any]:
    """Build and validate a MiniMax H3 / 10Eros-Max ComfyUI API workflow against /object_info."""
    required_nodes = list(H3_REQUIRED_NODES)
    if enable_audio:
        required_nodes.append("VAEDecodeAudio")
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
    clip_name = _h3_pick(clip_opts, H3_DEFAULT_TEXT_ENCODER, ("qwen3vl", "minimax"))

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

    h3_inputs: dict[str, Any] = {
        "clip": [H3_NODE_CLIP, 0],
        "vae": [H3_NODE_VIDEO_VAE, 0],
        "prompt": full_prompt,
        "width": int(width),
        "height": int(height),
        "length": int(length),
    }
    if first_image_name:
        prompt_graph[H3_NODE_FIRST_FRAME] = {
            "class_type": "LoadImage",
            "inputs": {"image": first_image_name},
        }
        h3_inputs["first_frame"] = [H3_NODE_FIRST_FRAME, 0]
    if last_image_name:
        prompt_graph[H3_NODE_LAST_FRAME] = {
            "class_type": "LoadImage",
            "inputs": {"image": last_image_name},
        }
        h3_inputs["last_frame"] = [H3_NODE_LAST_FRAME, 0]

    prompt_graph[H3_NODE_I2V] = {
        "class_type": "MiniMaxH3ImageToVideo",
        "inputs": h3_inputs,
    }

    used_cfg = max(1.0, float(cfg))
    if used_cfg > 1.0 and "CFGGuider" in object_info and "CLIPTextEncode" in object_info:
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
                "model": [H3_NODE_UNET, 0],
                "positive": [H3_NODE_I2V, 0],
                "negative": [H3_NODE_NEG_PROMPT, 0],
                "cfg": used_cfg,
            },
        }
    else:
        prompt_graph[H3_NODE_GUIDER] = {
            "class_type": "BasicGuider",
            "inputs": {
                "model": [H3_NODE_UNET, 0],
                "conditioning": [H3_NODE_I2V, 0],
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
            "model": [H3_NODE_UNET, 0],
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
            "latent_image": [H3_NODE_I2V, 1],
        },
    }
    prompt_graph[H3_NODE_VAE_DECODE] = {
        "class_type": "VAEDecode",
        "inputs": {
            "samples": [H3_NODE_SAMPLER, 0],
            "vae": [H3_NODE_VIDEO_VAE, 0],
        },
    }

    cv_schema = _h3_node_inputs(object_info["CreateVideo"])
    cv_inputs: dict[str, Any] = {
        "images": [H3_NODE_VAE_DECODE, 0],
        "fps": float(H3_FPS),
    }
    if enable_audio:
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
        f'<div style="border:1px solid {border_col};background:{bg_tint};border-radius:10px;'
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
) -> Iterator[tuple[str | None, str, str]]:
    """Run a MiniMax H3 / 10Eros-Max ComfyUI job and return the generated H.264 MP4 video."""
    started = time.monotonic()
    cancel_event = _get_cancel_event(session_id)
    cancel_event.clear()
    audio_on = bool(enable_audio)
    progress_title = (
        "MiniMax H3 · 10Eros-Max (Bild → Video + Ton)"
        if audio_on
        else "MiniMax H3 · 10Eros-Max (Bild → Video, ohne Ton)"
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
        width, height = compute_h3_dimensions(rgb_first, resolution_preset, aspect_preset)
        frame_count = h3_align_frame_count(duration_s, H3_FPS)
        used_steps = max(1, min(50, int(steps)))
        used_cfg = max(1.0, float(cfg))
        raw_seed = int(seed_input) if seed_input is not None else -1
        run_seed = random.randint(0, 2**53 - 1) if raw_seed < 0 else raw_seed

        is_quality = variant == H3_VARIANT_QUALITY
        model_file = H3_MODEL_QUALITY if is_quality else H3_MODEL_TURBO
        variant_short = "Qualität (raw)" if is_quality else "Turbo (Hybrid)"
        audio_label = "Ton: An" if audio_on else "Ton: Aus"

        running_status = (
            f"Läuft (MiniMax H3 | {variant_short} | {audio_label}): {model_file} | {width}×{height} | "
            f"{frame_count} Frames (~{frame_count / H3_FPS:.1f}s @ {H3_FPS} FPS) | "
            f"{used_steps} Steps | {sampler}/{scheduler} | CFG {used_cfg:.1f} | Seed: {run_seed}..."
        )
        progress(0.02, desc="Bereite MiniMax H3 Backend vor...")
        yield (
            gr.update(),
            render_progress_html(
                progress_title,
                detail=f"Bereite MiniMax H3 vor ({width}×{height}, {frame_count} Frames, {used_steps} Steps, {audio_label})...",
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
        object_info = fetch_object_info()

        prompt_graph = build_h3_i2v_graph(
            object_info=object_info,
            model_file=model_file,
            first_image_name=first_image_name,
            last_image_name=last_image_name,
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

        for ev_type, payload in iter_comfyui_job(
            prompt_graph=prompt_graph,
            client_id=client_id,
            node_labels=_H3_NODE_LABELS,
            step_node_offsets={H3_NODE_SAMPLER: (0, used_steps)},
            total_steps_hint=used_steps,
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

        elapsed = time.monotonic() - started
        progress(1.0, desc="Video fertig")
        status_msg = (
            f"OK (MiniMax H3 · 10Eros-Max) | Modus: {variant_short} | {audio_label} | Modell: {model_file} | "
            f"{width}×{height} | {frame_count} Frames ({H3_FPS} FPS) | "
            f"Steps: {used_steps} | {sampler}/{scheduler} | CFG: {used_cfg:.1f} | "
            f"Seed: {run_seed} | Dauer: {elapsed:.1f}s | Prompt-ID: {prompt_id}"
        )
        done_detail = (
            f"Video + Ton erstellt ({width}×{height}, {frame_count} Frames @ {H3_FPS} FPS)"
            if audio_on
            else f"Video (ohne Ton) erstellt ({width}×{height}, {frame_count} Frames @ {H3_FPS} FPS)"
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


def refresh_output_viewer(
    filter_text: str = "",
    limit_choice: Any = 50,
    prev_sig: str = "",
    current_video: str | None = None,
    force: bool = False,
    output_dir: Path = OUTPUT_DIR,
) -> tuple[Any, Any, Any, Any, Any]:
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
        )

    gallery_items = [
        (
            str(p),
            f"{rel} · {time.strftime('%H:%M:%S', time.localtime(mtime_ns / 1e9))}",
        )
        for p, rel, mtime_ns, _ in shown_images
    ]
    image_paths = [str(p) for p, _, _, _ in shown_images]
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
    )


def on_viewer_timer_tick(
    filter_text: str,
    limit_choice: Any,
    prev_sig: str,
    current_video: str | None,
) -> tuple[Any, Any, Any, Any, Any]:
    """Periodic 5s non-flickering refresh handler for the Live Output Viewer."""
    return refresh_output_viewer(
        filter_text, limit_choice, prev_sig, current_video, force=False
    )


def on_viewer_manual_refresh(
    filter_text: str,
    limit_choice: Any,
    prev_sig: str,
    current_video: str | None,
) -> tuple[Any, Any, Any, Any, Any]:
    """Forced refresh handler on load, filter change, limit change, or button click."""
    return refresh_output_viewer(
        filter_text, limit_choice, prev_sig, current_video, force=True
    )


def on_toggle_viewer_autorefresh(enabled: bool) -> Any:
    """Enable or pause the Live Output Viewer 5s auto-refresh timer."""
    return gr.Timer(active=bool(enabled))


def on_select_output_image(
    image_paths: list[str] | None, evt: gr.SelectData
) -> tuple[Any, str]:
    """Show the clicked output image in full preview along with resolution and file size."""
    paths = list(image_paths or [])
    try:
        idx = int(evt.index)
    except (TypeError, ValueError):
        return None, "*Ungültige Bildauswahl.*"
    if idx < 0 or idx >= len(paths):
        return None, "*Datei nicht mehr in der aktuellen Ansicht.*"

    img_path = Path(paths[idx])
    if not img_path.is_file():
        return None, "*Datei nicht mehr vorhanden.*"

    try:
        st = img_path.stat()
        size_bytes = st.st_size
        size_str = (
            f"{size_bytes / (1024 * 1024):.2f} MB"
            if size_bytes >= 1024 * 1024
            else f"{size_bytes / 1024:.1f} KB"
        )
        mtime_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))
        with Image.open(img_path) as im:
            w, h = im.size
        try:
            rel_label = img_path.resolve().relative_to(OUTPUT_DIR.resolve()).as_posix()
        except ValueError:
            rel_label = img_path.name
        meta_md = (
            f"**Datei:** `{rel_label}`\n\n"
            f"**Auflösung:** `{w} × {h} px` | **Größe:** `{size_str}` | **Gespeichert:** `{mtime_str}`"
        )
        return str(img_path), meta_md
    except OSError as exc:
        return None, f"*Fehler beim Lesen der Bilddatei: {exc}*"


def on_select_output_video(
    rel_path: str | None, output_dir: Path = OUTPUT_DIR
) -> str | None:
    """Resolve a selected relative video path safely inside output_dir."""
    if not rel_path:
        return None
    try:
        base_resolved = output_dir.resolve()
        candidate = (base_resolved / rel_path).resolve()
        if not candidate.is_relative_to(base_resolved) or not candidate.is_file():
            return None
        return str(candidate)
    except OSError:
        return None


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


def build_ui() -> gr.Blocks:
    """Create the Gradio Blocks application for Qwen-Image-2.1 and MiniMax H3 · 10Eros-Max."""
    initial_loras = scan_qwen_loras()
    initial_qwen_unets = scan_qwen_unets()
    default_qwen_lora = (
        QWEN_DEFAULT_LORA if QWEN_DEFAULT_LORA in initial_loras else "None"
    )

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

    with gr.Blocks(**blocks_kwargs) as demo:
        session_id_state = gr.State(value=lambda: str(uuid.uuid4()))
        last_qwen_image_state = gr.State(value=None)
        active_model_state = gr.State(value=MODEL_QWEN)

        gr.Markdown(
            "## Qwen-Image-2.1 & MiniMax H3 · 10Eros-Max Studio (ComfyUI Backend)\n"
            "**So funktioniert's:** ① Modell & Modus wählen → ② Bild hochladen → ③ (bei Inpainting) Maske festlegen → "
            "④ Prompt schreiben → ⑤ Preset wählen → ⑥ Generieren. Alle Details & Knopf-Erklärungen im Tab **Hilfe & Anleitung**."
        )

        with gr.Tabs():
            with gr.Tab("Studio (Generierung)"):
                with gr.Row():
                    model_select = gr.Dropdown(
                        choices=[MODEL_QWEN, MODEL_H3],
                        value=MODEL_QWEN,
                        label="Aktives Modell",
                        info="Wechselt zwischen Qwen-Image-2.1 (Bild-Edit / T2I / Inpainting) und MiniMax H3 · 10Eros-Max (Video + Ton). Leert VRAM (/free) beim Modellwechsel.",
                        interactive=True,
                        scale=3,
                    )
                    interrupt_all_btn = gr.Button(
                        "Sofort stoppen (ComfyUI)",
                        variant="stop",
                        scale=1,
                    )
                    free_vram_btn = gr.Button(
                        "VRAM / RAM jetzt leeren (/free)",
                        variant="secondary",
                        scale=1,
                    )
                gr.Markdown(
                    "ℹ️ **Sofort stoppen** bricht die laufende Generierung sofort ab und leert die Warteschlange (fertige Bilder bleiben). "
                    "**VRAM / RAM jetzt leeren** entlädt alle Modelle aus dem Grafikspeicher – hilfreich bei Speicherfehlern; die nächste Generierung lädt die Modelle neu (dauert länger)."
                )

                with gr.Row():
                    with gr.Column(scale=1):
                        with gr.Column(visible=True) as qwen_panel:
                            gr.Markdown("### ① Modus wählen")
                            qwen_mode_in = gr.Radio(
                                choices=QWEN_MODE_CHOICES,
                                value=QWEN_MODE_STANDARD,
                                label="Modus (Edit / Inpainting)",
                                info="Bestimmt, ob das ganze Bild bearbeitet wird oder nur ein maskierter Bereich.",
                            )
                            gr.Markdown(
                                "ℹ️ **Standard:** Bearbeitet das ganze Bild (oder erzeugt ohne Bild per Text-zu-Bild). "
                                "**Inpainting per Prompt:** Findet Objekte automatisch per englischem Begriff (z. B. `clothing`). "
                                "**Manuelles Inpainting:** Du malst die Maske selbst mit dem roten Pinsel – alles außerhalb bleibt 100 % unverändert."
                            )

                            gr.Markdown("### ② Bild(er) hochladen")
                            qwen_image_in = gr.Image(
                                label="Eingabebild (<image1>) – im Standard-Modus leer lassen für reines Text-zu-Bild",
                                type="pil",
                                image_mode="RGB",
                                sources=("upload", "clipboard"),
                                visible=True,
                            )
                            with gr.Accordion(
                                "Bulk-Modus: Mehrere Bilder gleichzeitig verarbeiten (Standard & Prompt-Inpainting)",
                                open=False,
                                visible=True,
                            ) as qwen_bulk_accordion:
                                gr.Markdown(
                                    "ℹ️ Mehrere Bilder nacheinander verarbeiten und gemeinsam als ZIP herunterladen (nicht im manuellen Pinsel-Modus verfügbar)."
                                )
                                qwen_bulk_images_in = gr.File(
                                    label="Bulk-Eingabebilder (mehrere Bilder auswählen – überschreibt Einzelbild solange befüllt)",
                                    file_count="multiple",
                                    file_types=["image"],
                                    type="filepath",
                                )
                            with gr.Accordion("Optionales Referenzbild (<image2>)", open=False):
                                gr.Markdown(
                                    "ℹ️ Optionales zweites Bild (z. B. Outfit oder Stil) – im Prompt als `<image2>` ansprechen."
                                )
                                qwen_ref_image_in = gr.Image(
                                    label="Referenzbild (<image2>)",
                                    type="pil",
                                    image_mode="RGB",
                                    sources=("upload", "clipboard"),
                                )

                            with gr.Group(visible=False) as qwen_inpaint_prompt_group:
                                gr.Markdown("### ③ Maske festlegen (Auto-Maske per Prompt)")
                                with gr.Row():
                                    qwen_mask_prompt_in = gr.Textbox(
                                        label="Masken-Prompt (Objekt für Auto-Maske)",
                                        info="Englische Objektbezeichnung für automatische Segmentierung (z. B. clothing, shirt, dress, pants, bikini).",
                                        value=QWEN_DEFAULT_MASK_PROMPT,
                                        placeholder="z. B. clothing, shirt, top, dress, skirt, pants, underwear",
                                        scale=3,
                                    )
                                    qwen_mask_index_in = gr.Textbox(
                                        label="Objekt-Index (optional)",
                                        info="Leer = alle Treffer; z. B. 0 oder 0,1.",
                                        value="",
                                        placeholder="leer = alle",
                                        scale=1,
                                    )
                                    qwen_preview_mask_btn = gr.Button(
                                        "Nur Maske testen (Vorschau)",
                                        variant="secondary",
                                        scale=1,
                                    )
                                gr.Markdown(
                                    "ℹ️ **Nur Maske testen** erzeugt nur die Maske (rechts als Vorschau), ohne ein Bild zu generieren – schnell zum Prüfen des Masken-Prompts."
                                )

                            with gr.Group(visible=False) as qwen_inpaint_manual_group:
                                gr.Markdown("### ③ Maske festlegen (Manuell per Pinsel)")
                                gr.Markdown(
                                    "ℹ️ Das oben unter ② hochgeladene Bild erscheint automatisch (max. 1024 px) im Masken-Editor. "
                                    "Mit **🖌 Pinsel** markierst du den zu ändernden Bereich, **⌫ Radierer** / **↶ Rückgängig** / **✕ Maske leeren** korrigieren. "
                                    "**Zoom** über Mausrad oder **+ / −** (**100%** setzt zurück), **Verschieben** über **✋ Verschieben**, Rechts-/Mittelklick-Ziehen oder `Leertaste`+Ziehen, "
                                    "**⛶ Vollbildmodus** vergrößert auf den ganzen Bildschirm (Beenden mit `Esc`). Beim Malen wird nichts hochgeladen – "
                                    "die Maske wird erst beim Generieren einmalig übertragen und auf das Original in voller Auflösung skaliert."
                                )
                                qwen_editor_load_btn = gr.Button(
                                    "Bild in Masken-Editor laden / Maske zurücksetzen",
                                    variant="secondary",
                                )
                                gr.HTML(
                                    value=QWEN_MASK_PAINTER_HTML,
                                    elem_id=QWEN_MASK_PAINTER_HOST_ID,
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
                                    "Optional: Fertige binäre Maske hochladen (überschreibt Pinsel)",
                                    open=False,
                                ):
                                    qwen_mask_override_in = gr.Image(
                                        label="Binäre Maske (Weiß = Inpaint, Schwarz = Original behalten)",
                                        type="pil",
                                        image_mode="L",
                                        sources=("upload", "clipboard"),
                                    )

                            with gr.Group(visible=False) as qwen_inpaint_controls_group:
                                with gr.Row():
                                    qwen_mask_blur_in = gr.Slider(
                                        label="Mask Blur (px)",
                                        info="Weicher Übergang (Feathering) zum 100 % unberührten Originalfoto (Standard 16 px).",
                                        minimum=0,
                                        maximum=32,
                                        step=1,
                                        value=QWEN_DEFAULT_MASK_BLUR,
                                    )
                                    qwen_mask_grow_in = gr.Slider(
                                        label="Mask Grow (px)",
                                        info="Erweitert die Maske um N Pixel vor dem Weichzeichnen (Standard 8 px).",
                                        minimum=0,
                                        maximum=24,
                                        step=1,
                                        value=QWEN_DEFAULT_MASK_GROW,
                                    )

                            gr.Markdown("### ④ Prompt schreiben")
                            qwen_prompt_in = gr.Textbox(
                                label="Änderungs-Prompt",
                                info="Beschreibe gezielt was geändert wird und was gleich bleiben soll (bei 2 Bildern <image1> und <image2> nennen).",
                                lines=4,
                                placeholder="z. B. Ändere das Outfit zu ..., behalte Gesicht, Pose, Körperproportionen und Beleuchtung bei (bei 2 Bildern <image1> und <image2> verwenden)",
                            )

                            gr.Markdown("### ⑤ Preset & Geschwindigkeit")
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
                                qwen_turbo_in = gr.Checkbox(
                                    label="Turbo-Modus (8 Steps)",
                                    info="Aktiviert 8-Step Turbo-LoRA, 8 Steps, CFG 1.0 & euler/simple, ohne Prompt oder Denoise zu ändern.",
                                    value=False,
                                    scale=2,
                                )
                            with gr.Row():
                                qwen_preset_turbo_btn = gr.Button("Turbo", variant="secondary")
                                qwen_preset_turbonu_btn = gr.Button("turbonu", variant="secondary")
                                qwen_preset_quality_btn = gr.Button("Max-Qualität", variant="secondary")
                            with gr.Row():
                                qwen_preset_nacktscanner_btn = gr.Button("nacktscanner", variant="secondary")
                                qwen_preset_nacktscanner_quality_btn = gr.Button("nacktscanner quality", variant="secondary")
                                qwen_preset_breast_sag_btn = gr.Button("Quality Breast more real sag", variant="secondary")
                            with gr.Row():
                                qwen_preset_transbikini_btn = gr.Button("transbikini", variant="secondary")
                            qwen_denoise_in = gr.Slider(
                                label="Denoising Strength",
                                info="Gilt für alle Presets & Modi (bleibt beim Preset-Wechsel erhalten). 1.00 = nativer Qwen-Edit (Standard & Pflicht bei T2I). < 1.00 = Img2Img-Latent: 0.35–0.65 erhält Falten & Konturen stark; 0.70–0.90 stärkere Änderung.",
                                minimum=0.10,
                                maximum=1.0,
                                step=0.01,
                                value=QWEN_DEFAULT_DENOISE,
                            )
                            gr.Markdown(
                                "ℹ️ **Was machen die Presets?** *(lassen Denoising Strength, Modus & Maske unverändert)*\n\n"
                                "| Preset | Steps / CFG | Modell / LoRAs | Sampler | Auflösung / Varianten | Prompt & Boost |\n"
                                "| --- | --- | --- | --- | --- | --- |\n"
                                "| **Turbo** | 8 / CFG 1.0 | Omni 1.0 + Turbo 1.0 | euler/simple | Original / unverändert | Prompt bleibt, Realismus an |\n"
                                "| **turbonu** | 8 / CFG 1.0 | BF16, Omni 1.0 + Turbo 1.0 | euler/simple | Original / 5 Varianten | Auto-Prompt, Realismus an |\n"
                                "| **Max-Qualität** | 26 / CFG 3.5 | BF16, Omni 0.80 | res_multistep/simple | 1280 px / 2 Varianten | Auto-Prompt, Realismus aus |\n"
                                "| **nacktscanner** | 8 / CFG 1.0 | BF16, Omni 1.0 + Turbo 1.0 | euler/simple | 1280 px / 2 Varianten | Semi-Sheer-Prompt, Realismus an |\n"
                                "| **nacktscanner quality** | 26 / CFG 5.0 | BF16, Omni 1.0 | res_multistep/simple | 1280 px / 2 Varianten | Semi-Sheer-Prompt, Realismus aus |\n"
                                "| **Quality Breast more real sag** | 26 / CFG 3.5 | BF16, Omni 1.0 | res_multistep/simple | 1280 px / 2 Varianten | Breast-Sag-Prompt, Realismus aus |\n"
                                "| **transbikini** | 8 / CFG 1.0 | BF16, Omni 1.0 + Turbo 1.0 | euler/simple | 1280 px / 2 Varianten | Translucent-Bikini-Prompt, Realismus an |"
                            )

                            gr.Markdown("### ⑥ Generieren")
                            qwen_num_generations_in = gr.Slider(
                                label="Anzahl Generierungen",
                                info="Erzeugt N Varianten pro Eingabebild nacheinander (im Bulk-Modus: Bilder × Varianten, VRAM-sicher).",
                                minimum=1,
                                maximum=MAX_GENERATIONS,
                                step=1,
                                value=1,
                            )
                            with gr.Row():
                                qwen_run_btn = gr.Button(
                                    "▶ Generieren",
                                    variant="primary",
                                    scale=3,
                                )
                                qwen_cancel_btn = gr.Button(
                                    "■ Sofort abbrechen",
                                    variant="stop",
                                    scale=1,
                                )
                            gr.Markdown(
                                "ℹ️ **▶ Generieren** startet die Bildbearbeitung mit den aktuellen Einstellungen. "
                                "**■ Sofort abbrechen** stoppt den laufenden ComfyUI-Job sofort und leert die Warteschlange."
                            )
                            qwen_bulk_zip_out = gr.File(
                                label="Bulk-Download (alle generierten Bilder als ZIP)",
                                interactive=False,
                                visible=False,
                            )

                            with gr.Accordion(
                                "Feineinstellungen für Fortgeschrittene (optional)",
                                open=False,
                            ):
                                with gr.Row():
                                    gr.Markdown("#### Qwen-Image-2.1 LoRAs (`/workspace/ComfyUI/models/loras`)")
                                    qwen_refresh_btn = gr.Button("LoRAs aktualisieren", scale=1)
                                gr.Markdown(
                                    "ℹ️ **LoRAs aktualisieren** liest den LoRA-Ordner neu ein, z. B. nach dem Hochladen neuer LoRAs – kein Neustart nötig."
                                )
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

                        with gr.Column(visible=False) as h3_panel:
                            h3_variant_in = gr.Radio(
                                choices=[H3_VARIANT_TURBO, H3_VARIANT_QUALITY],
                                value=H3_VARIANT_TURBO,
                                label="MiniMax H3 / 10Eros-Max Modus",
                                info="Turbo: 8 Steps, ca. 1–3 Min. Qualität: 20 Steps ohne Turbo, deutlich langsamer, besserer Ton.",
                            )
                            h3_audio_enabled_in = gr.Checkbox(
                                label="🔊 Nativen H3-Ton (Audio) generieren",
                                value=True,
                                info="Deaktivieren erzeugt ein stummes MP4 ohne Tonspur und überspringt das Audio-VAE-Decoding.",
                            )
                            gr.Markdown("### ① Startbild & optional Endbild")
                            h3_image_in = gr.Image(
                                label="Startbild (First Frame)",
                                type="pil",
                                image_mode="RGB",
                                sources=("upload", "clipboard"),
                            )
                            with gr.Accordion("Endbild (optional, First-Last-Frame)", open=False):
                                h3_last_image_in = gr.Image(
                                    label="Endbild (Last Frame, optional)",
                                    type="pil",
                                    image_mode="RGB",
                                    sources=("upload", "clipboard"),
                                )
                            gr.Markdown("### ② Szene-, Bewegungs- & Audio-Prompt")
                            h3_prompt_in = gr.Textbox(
                                label="Video- & Kamera-Prompt",
                                info="Beschreibe Szene, Kamerabewegung und Aktion präzise auf Englisch (oder Stichworte eingeben und mit ✨ Prompt verbessern ausbauen).",
                                lines=4,
                                placeholder="z. B. Subtle natural breathing, gentle head turn toward the camera, soft hair movement in a light breeze, slow cinematic dolly-in, natural realistic body proportions",
                            )
                            h3_audio_prompt_in = gr.Textbox(
                                label="Audio-Prompt (optional, nativer H3-Stereo-Ton)",
                                info="Beschreibe Sprache, Atem, Raumklang, Geräusche oder Musik auf Englisch.",
                                lines=2,
                                placeholder="z. B. Soft ambient room tone, quiet gentle breathing, subtle fabric rustle",
                                visible=True,
                            )
                            h3_enhance_btn = gr.Button(
                                "✨ Prompt verbessern (KI – erkennt Startbild)",
                                variant="secondary",
                            )
                            gr.Markdown(
                                "ℹ️ **Prompt-KI:** Nutzt lokal `Huihui-Qwen3-VL-4B-abliterated` on-demand "
                                "(beim ersten Klick ~8.9 GB Download); übersetzt/erweitert Stichworte passend zum Startbild für MiniMax H3."
                            )
                            gr.Markdown("### ③ Dauer, Auflösung, Seitenverhältnis & Seed")
                            with gr.Row():
                                h3_duration_in = gr.Slider(
                                    label="Videodauer (Sekunden @ 24 FPS, 17k+5 Raster)",
                                    info="Wird automatisch auf das H3-Raster (17k + 5 Frames @ 24 FPS, z. B. 5 s = 124 Frames) gerundet.",
                                    minimum=2.0,
                                    maximum=15.0,
                                    step=0.5,
                                    value=5.0,
                                )
                                h3_resolution_in = gr.Dropdown(
                                    label="Auflösung",
                                    info="480p = schnell & stabil. 720p = schärfer, aber deutlich längere Laufzeit.",
                                    choices=H3_RES_CHOICES,
                                    value=H3_RES_480P,
                                )
                                h3_aspect_in = gr.Dropdown(
                                    label="Seitenverhältnis",
                                    choices=H3_ASPECT_CHOICES,
                                    value=H3_ASPECT_AUTO,
                                )
                                h3_seed_in = gr.Number(
                                    label="Seed (-1 = Zufall)",
                                    info="Fester Seed wiederholt dieselbe Bewegung/Kamera für gezielte Tests.",
                                    value=-1,
                                    precision=0,
                                )
                            gr.Markdown("### ④ Erweitert (Sampler, Steps & CFG)")
                            with gr.Accordion(
                                "Erweitert (Steps, Sampler, Scheduler, CFG & Negativ-Prompt)",
                                open=False,
                            ):
                                with gr.Row():
                                    h3_steps_in = gr.Slider(
                                        label="Steps",
                                        minimum=4,
                                        maximum=40,
                                        step=1,
                                        value=H3_TURBO_STEPS,
                                    )
                                    h3_sampler_in = gr.Dropdown(
                                        label="Sampler",
                                        choices=H3_SAMPLER_CHOICES,
                                        value=H3_TURBO_SAMPLER,
                                        allow_custom_value=True,
                                    )
                                    h3_scheduler_in = gr.Dropdown(
                                        label="Scheduler",
                                        choices=H3_SCHEDULER_CHOICES,
                                        value=H3_TURBO_SCHEDULER,
                                        allow_custom_value=True,
                                    )
                                h3_cfg_in = gr.Slider(
                                    label="CFG Scale",
                                    info="1.0 = BasicGuider / Standard. > 1.0 aktiviert den Negativ-Prompt und verdoppelt die Rechenzeit.",
                                    minimum=1.0,
                                    maximum=6.0,
                                    step=0.5,
                                    value=H3_DEFAULT_CFG,
                                )
                                h3_neg_prompt_in = gr.Textbox(
                                    label="Negativ-Prompt (nur aktiv bei CFG > 1.0)",
                                    lines=2,
                                    value="",
                                )
                            gr.Markdown("### ⑤ Video + Ton generieren")
                            with gr.Row():
                                h3_run_btn = gr.Button(
                                    H3_RUN_LABEL_WITH_AUDIO,
                                    variant="primary",
                                    scale=3,
                                )
                                h3_cancel_btn = gr.Button(
                                    "■ Sofort abbrechen",
                                    variant="stop",
                                    scale=1,
                                )
                            gr.Markdown(
                                "ℹ️ **GPU-Hinweis:** Empfohlen ist **RTX 5090 / RTX PRO 6000 (Blackwell, ≥ 32 GB VRAM)**; "
                                "der `nvfp4`-Text-Encoder ist für Blackwell optimiert."
                            )

                    with gr.Column(scale=1):
                        latest_result_out = gr.Image(
                            label="Aktuelles Ergebnis (Direktansicht / Download)",
                            type="pil",
                            format="png",
                            interactive=False,
                            height=520,
                            visible=True,
                        )
                        result_out = gr.Gallery(
                            label="Ergebnis-Galerie (alle Varianten)",
                            columns=2,
                            object_fit="contain",
                            allow_preview=True,
                            height=300,
                            visible=True,
                        )
                        qwen_mask_preview_out = gr.Image(
                            label="Masken-Vorschau (Inpainting)",
                            type="pil",
                            format="png",
                            interactive=False,
                            height=240,
                            visible=False,
                        )
                        send_to_video_btn = gr.Button(
                            "Letztes Qwen-Bild → MiniMax H3 übernehmen",
                            variant="secondary",
                            visible=True,
                        )
                        gr.Markdown(
                            "ℹ️ Übernimmt das zuletzt erzeugte Qwen-Bild direkt als Startbild für MiniMax H3, leert den VRAM und wechselt in den Video-Modus."
                        )
                        video_out = gr.Video(
                            label="Generiertes Video (MiniMax H3 · 10Eros-Max – H.264 MP4 + Ton)",
                            height=560,
                            visible=False,
                        )
                        progress_html_out = gr.HTML(
                            value=render_progress_html(
                                "Bereit",
                                "Wähle ein Modell und starte eine Generierung.",
                                percent=0.0,
                                state="idle",
                            )
                        )
                        gr.Markdown("ℹ️ Zeigt Fortschritt, verwendete Einstellungen und Fehlermeldungen:")
                        status_out = gr.Textbox(
                            label="Status / Fehler",
                            lines=6,
                            interactive=False,
                        )

            with gr.Tab("Output-Viewer (Live)"):
                viewer_paths_state = gr.State(value=[])
                viewer_sig_state = gr.State(value="")
                viewer_timer = gr.Timer(value=5.0, active=True)

                gr.Markdown(
                    "ℹ️ **So nutzt du den Output-Viewer:** Mit **Filter** grenzt du Dateinamen ein (z. B. `qwen21_inpaint`), "
                    "**Anzeige-Limit** steuert die Galerie-Anzahl, **Live Auto-Refresh** aktualisiert alle 5 Sekunden automatisch (auch während laufender Jobs) "
                    "und **Jetzt aktualisieren** liest `/workspace/output` sofort neu ein. Klicke links auf ein Bild für Großansicht & Metadaten; "
                    "**Angezeigte Bilder als ZIP packen** schnürt ein ZIP-Archiv. Videos lassen sich unten per Dropdown abspielen."
                )

                with gr.Row():
                    viewer_filter_in = gr.Textbox(
                        label="Filter (Dateiname / Unterordner)",
                        placeholder="z. B. qwen21_edit, qwen21_inpaint, 00012 (leer = alle)",
                        value="",
                        scale=3,
                    )
                    viewer_limit_in = gr.Dropdown(
                        label="Anzeige-Limit",
                        choices=VIEWER_LIMIT_CHOICES,
                        value=50,
                        scale=1,
                    )
                    viewer_autorefresh_in = gr.Checkbox(
                        label="Live Auto-Refresh (alle 5 s)",
                        value=True,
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
                            label="Live-Ordner /workspace/output (neueste zuerst – Klick für Großansicht)",
                            columns=4,
                            rows=3,
                            object_fit="contain",
                            allow_preview=True,
                            height=620,
                        )
                    with gr.Column(scale=2):
                        viewer_selected_img_out = gr.Image(
                            label="Großansicht / Direkt-Download (ausgewähltes Bild)",
                            type="filepath",
                            interactive=False,
                            height=520,
                        )
                        viewer_selected_meta_md = gr.Markdown(
                            value="*Klicke links ein Bild an, um Großansicht, Auflösung & Dateigröße anzuzeigen.*"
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

                with gr.Accordion("Videos im Output-Ordner (.mp4 / .webm)", open=False):
                    viewer_video_select = gr.Dropdown(
                        label="Gespeichertes Video auswählen",
                        choices=[],
                        value=None,
                        allow_custom_value=True,
                    )
                    viewer_video_out = gr.Video(
                        label="Video-Vorschau",
                        height=420,
                    )

            with gr.Tab("Hilfe & Anleitung"):
                gr.Markdown(value=HELP_GUIDE_MD)

        model_select.change(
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
                active_model_state,
                status_out,
            ],
        )
        interrupt_all_btn.click(
            fn=request_cancel,
            inputs=[session_id_state],
            outputs=[status_out],
            queue=False,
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
        qwen_refresh_btn.click(
            fn=refresh_qwen_loras,
            inputs=[qwen_lora_1_in, qwen_lora_2_in],
            outputs=[qwen_lora_1_in, qwen_lora_2_in],
        )
        def on_h3_variant_change(variant: str) -> tuple[Any, Any, Any, str]:
            if variant == H3_VARIANT_QUALITY:
                return (
                    gr.update(value=H3_QUALITY_STEPS),
                    gr.update(value=H3_QUALITY_SAMPLER),
                    gr.update(value=H3_QUALITY_SCHEDULER),
                    "MiniMax H3 Modus: Qualität (ohne Turbo, 20 Steps, res_multistep/simple)",
                )
            return (
                gr.update(value=H3_TURBO_STEPS),
                gr.update(value=H3_TURBO_SAMPLER),
                gr.update(value=H3_TURBO_SCHEDULER),
                "MiniMax H3 Modus: Turbo (8 Steps, euler/simple)",
            )

        h3_variant_in.input(
            fn=on_h3_variant_change,
            inputs=[h3_variant_in],
            outputs=[h3_steps_in, h3_sampler_in, h3_scheduler_in, status_out],
            queue=False,
        )

        def on_h3_audio_toggle(enabled: bool) -> tuple[Any, Any]:
            on = bool(enabled)
            return (
                gr.update(visible=on),
                gr.update(value=H3_RUN_LABEL_WITH_AUDIO if on else H3_RUN_LABEL_NO_AUDIO),
            )

        h3_audio_enabled_in.change(
            fn=on_h3_audio_toggle,
            inputs=[h3_audio_enabled_in],
            outputs=[h3_audio_prompt_in, h3_run_btn],
            queue=False,
        )
        h3_enhance_btn.click(
            fn=enhance_h3_prompt,
            inputs=[
                h3_image_in,
                h3_last_image_in,
                h3_prompt_in,
                h3_audio_prompt_in,
                h3_duration_in,
                h3_audio_enabled_in,
            ],
            outputs=[h3_prompt_in, h3_audio_prompt_in, status_out],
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
            qwen_unet_in,
            qwen_prompt_in,
            qwen_cache_dtype_in,
            qwen_num_generations_in,
            qwen_denoise_in,
            qwen_turbo_in,
            status_out,
        ]
        qwen_turbo_in.input(
            fn=toggle_qwen_turbo,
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
            fn=lambda d: apply_qwen_preset("turbo", d),
            inputs=[qwen_denoise_in],
            outputs=qwen_preset_outputs,
        )
        qwen_preset_turbonu_btn.click(
            fn=lambda d: apply_qwen_preset("turbonu", d),
            inputs=[qwen_denoise_in],
            outputs=qwen_preset_outputs,
        )
        qwen_preset_nacktscanner_btn.click(
            fn=lambda d: apply_qwen_preset("nacktscanner", d),
            inputs=[qwen_denoise_in],
            outputs=qwen_preset_outputs,
        )
        qwen_preset_nacktscanner_quality_btn.click(
            fn=lambda d: apply_qwen_preset("nacktscanner_quality", d),
            inputs=[qwen_denoise_in],
            outputs=qwen_preset_outputs,
        )
        qwen_preset_breast_sag_btn.click(
            fn=lambda d: apply_qwen_preset("quality_breast_more_real_sag", d),
            inputs=[qwen_denoise_in],
            outputs=qwen_preset_outputs,
        )
        qwen_preset_transbikini_btn.click(
            fn=lambda d: apply_qwen_preset("transbikini", d),
            inputs=[qwen_denoise_in],
            outputs=qwen_preset_outputs,
        )
        qwen_preset_quality_btn.click(
            fn=lambda d: apply_qwen_preset("quality", d),
            inputs=[qwen_denoise_in],
            outputs=qwen_preset_outputs,
        )
        qwen_mode_in.change(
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
        )
        qwen_image_in.upload(
            fn=load_image_into_mask_editor,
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
        qwen_mode_in.change(
            fn=load_image_into_mask_editor,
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
        qwen_editor_load_btn.click(
            fn=load_image_into_mask_editor,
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
        qwen_preview_mask_btn.click(
            fn=run_qwen_auto_mask_preview,
            inputs=[
                qwen_image_in,
                qwen_bulk_images_in,
                qwen_mask_prompt_in,
                qwen_mask_index_in,
                qwen_mask_blur_in,
                qwen_mask_grow_in,
                session_id_state,
            ],
            outputs=[qwen_mask_preview_out, progress_html_out, status_out],
        )
        qwen_run_btn.click(
            fn=None,
            inputs=[],
            outputs=[qwen_mask_data_in],
            js=QWEN_MASK_EXPORT_JS,
            queue=False,
        ).then(
            fn=run_qwen_edit,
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
                session_id_state,
            ],
            outputs=[
                latest_result_out,
                result_out,
                last_qwen_image_state,
                qwen_mask_preview_out,
                qwen_bulk_zip_out,
                progress_html_out,
                status_out,
            ],
        )
        qwen_cancel_btn.click(
            fn=request_cancel,
            inputs=[session_id_state],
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
                active_model_state,
                status_out,
            ],
        )
        h3_run_btn.click(
            fn=run_h3_i2v,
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
                session_id_state,
            ],
            outputs=[video_out, progress_html_out, status_out],
        )
        h3_cancel_btn.click(
            fn=request_cancel,
            inputs=[session_id_state],
            outputs=[status_out],
            queue=False,
        )

        viewer_outputs = [
            viewer_gallery_out,
            viewer_paths_state,
            viewer_info_md,
            viewer_video_select,
            viewer_sig_state,
        ]
        viewer_inputs = [
            viewer_filter_in,
            viewer_limit_in,
            viewer_sig_state,
            viewer_video_select,
        ]
        demo.load(
            fn=on_viewer_manual_refresh,
            inputs=viewer_inputs,
            outputs=viewer_outputs,
            queue=False,
        )
        demo.load(
            fn=None,
            inputs=[],
            outputs=[],
            js=QWEN_MASK_PAINTER_INIT_JS,
            queue=False,
        )
        viewer_timer.tick(
            fn=on_viewer_timer_tick,
            inputs=viewer_inputs,
            outputs=viewer_outputs,
            queue=False,
        )
        viewer_refresh_btn.click(
            fn=on_viewer_manual_refresh,
            inputs=viewer_inputs,
            outputs=viewer_outputs,
            queue=False,
        )
        viewer_filter_in.submit(
            fn=on_viewer_manual_refresh,
            inputs=viewer_inputs,
            outputs=viewer_outputs,
            queue=False,
        )
        viewer_limit_in.change(
            fn=on_viewer_manual_refresh,
            inputs=viewer_inputs,
            outputs=viewer_outputs,
            queue=False,
        )
        viewer_autorefresh_in.change(
            fn=on_toggle_viewer_autorefresh,
            inputs=[viewer_autorefresh_in],
            outputs=[viewer_timer],
            queue=False,
        )
        viewer_gallery_out.select(
            fn=on_select_output_image,
            inputs=[viewer_paths_state],
            outputs=[viewer_selected_img_out, viewer_selected_meta_md],
            queue=False,
        )
        viewer_video_select.change(
            fn=on_select_output_video,
            inputs=[viewer_video_select],
            outputs=[viewer_video_out],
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
    app = build_ui()
    launch_kwargs: dict[str, Any] = {
        "server_name": GRADIO_HOST,
        "server_port": GRADIO_PORT,
        "allowed_paths": [str(OUTPUT_DIR)],
    }
    if _launch_accepts_css():
        launch_kwargs["css"] = CUSTOM_CSS
    app.launch(**launch_kwargs)

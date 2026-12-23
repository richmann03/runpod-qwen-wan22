# Projektstatus & Session-Handoff (`runpod-flux-inpaint`)

Stand: **2026-12-23** *(Startbild-Face-Fix ONNX auf `main` & live auf Pod `675b247th1xw7p`; vorheriger Stand `058f044` mit 2-Pass MiniMax-H3 3D-Latent-Upscaler + Ref2VA/Start-Anker; Single-Session-Tag `pre-single-session` auf `7928eb2`)*

---

## 1. Runpod-Ressourcen & laufende Kosten

| Ressource | Name | ID | Details & Status | Kosten |
| --- | --- | --- | --- | --- |
| **Custom Template** | `qwen-wan22-auto` | `7p1u24a455` | Image `ghcr.io/richmann03/runpod-qwen-wan22:v2` *(public GHCR, automatischer CI-Build bei Push auf `main`)*, Container-Disk `160 GB`, Mounts `{}` (kein Volume-Mount nötig), Ports `7860/http`, `8188/http`, `8888/http`, `22/tcp`, `startJupyter: true`, `startSsh: true`, CUDA `12.8–13.2`, Env `CIVITAI_API_KEY={{ RUNPOD_SECRET_CIVITAI_API_KEY }}`, `HF_TOKEN={{ RUNPOD_SECRET_HF_TOKEN }}` | `$0.00` *(Container-Disk beim laufenden Pod `~$0.022/hr`)* |
| **Account Secrets** | `CIVITAI_API_KEY` / `HF_TOKEN` | `00d0rqg54r` / `i7feupoosi` | Verschlüsselte Account-Secrets (`write-only`) für automatische Modell-Downloads | `$0.00` |
| **Network Volumes** | — | — | `0` Volumes (`flux-anatomy-vol` / `346fbhbssq` in `EU-RO-1` gelöscht) | **`$0.00/Monat`** |
| **Legacy-Template** | `flux-anatomy-inpaint` | `3821ev15kg` | Altes Volume-Template (`runpod/pytorch:2.4.0-...`), ersetzt durch `qwen-wan22-auto` (`7p1u24a455`) | `$0.00` |
| **Laufende Pods** | — | — | Keine laufenden Pods (`list-pods` leer; früherer Pod `fast_azure_gazelle` existiert nicht mehr) — in neuer Session immer per `list-pods` prüfen! | **`$0.00/hr`** |

### Selbststart im Browser (ohne Antigravity & ohne Network Volume)
1. **https://console.runpod.io/deploy** öffnen (`Network Volume` leer lassen).
2. Oben rechts **Change Template → My templates → `qwen-wan22-auto`** (`7p1u24a455`) wählen.
3. **Beliebige GPU ≥ 32 GB VRAM** wählen (empfohlen: **`RTX 5090`**, `RTX PRO 6000`, `RTX 6000 Ada`, `L40S` oder `NVIDIA A40` — der `INT8 ConvRot`-Text-Encoder von MiniMax H3 läuft nativ auf Blackwell, Ada und Ampere ohne NVFP4-Zwang). `Total disk: 160 GB` ist bereits gesetzt, keine Mount-Warnung → **Deploy Pod**.
4. **Gesamtstartzeit ca. 10–15 Minuten** (1–3 Min. Image-Pull/Boot, Auto-Download von ~108 GB nach `/workspace/ComfyUI/models/`, Fortschritt in `/workspace/logs/download.log`, 20–30 Sek. Start von ComfyUI `8188` + Gradio `7860`; beim ersten Auto-Maske-Lauf einmalig +20–40 Sek. für Florence-2/SAM2).
5. Unter **Connect** öffnen: **Port `7860`** (Gradio Web-UI), **Port `8188`** (ComfyUI), **Port `8888`** (JupyterLab).
6. **Terminate statt Stop:** Da bewusst kein Network Volume (`mounts: {}`) gemountet wird, setzt **Stop** die `160 GB` Container-Disk ohnehin zurück und bindet den Pod fest an eine Host-GPU. Deshalb zuerst gewünschte Outputs herunterladen, danach **Pods → Terminate** → sofort **`$0.00/hr`** und **`$0.00/Monat`**.

---

## 2. GitHub, Custom Image & Container-Struktur

- **GitHub-Repository:** `https://github.com/richmann03/runpod-qwen-wan22` (Branch `main`)
- **GitHub Actions CI:** `.github/workflows/build-image.yml` → baut `linux/amd64` und pusht nach `ghcr.io/richmann03/runpod-qwen-wan22:v2`
- **Container-Layout (im Image unter `/opt`, Modelle/Outputs auf `/workspace`):**
  - `/opt/uv`, `/opt/python` (Python `3.11`), `/opt/venv` (`torch==2.11.0+cu128`, `gradio>=5.0.0`, `huggingface_hub`, `hf_xet`)
  - `/opt/ComfyUI` inkl. `ComfyUI-Manager`, `rgthree-comfy`, `ComfyUI-Florence2` und `ComfyUI-segment-anything-2`
  - `/opt/app/webui/app.py`, `/opt/app/workflows/qwen_21_edit_api.json`
  - `/opt/app/{download_models.py,boot.sh,entrypoint.sh}` (`entrypoint.sh` startet `boot.sh &` und `exec /start.sh` für SSH & JupyterLab; `boot.sh` legt u. a. `/workspace/ComfyUI/models/{LLM,sam2}` an)
  - Symlinks beim Boot: `/opt/ComfyUI/{models,output,input}` → `/workspace/ComfyUI/models`, `/workspace/output`, `/workspace/input`

---

## 3. Lokale Dateien (`c:\Users\richa\Projekte\runpod-flux-inpaint`)

- `GEMINI.md` — Verbindliche Projektregeln **(a)** bis **(g)**
- `Dockerfile`, `.dockerignore`, `.github/workflows/build-image.yml` — Image-Rezept & GHCR-Pipeline (`v2`)
- `docker/download_models.py`, `docker/boot.sh`, `docker/entrypoint.sh` — Auto-Download & Container-Start (`LF`; `boot.sh` legt `/workspace/.ui_state` an und exportiert `UI_STATE_DIR`)
- `webui/app.py` — Gradio Studio (`7860`) als **Single-Session-App** (`SingleSessionStore` unter `/workspace/.ui_state` + entkoppelter `SingleSessionJobManager` mit 1,5-s-`gr.Timer`-Sync & flackerfreien Revisionszählern für PC ↔ Smartphone, sperr-resistente Hintergrund-Jobs, geräteübergreifender Sofort-Abbruch via `POST /interrupt` + `POST /queue {"clear": true}`), responsives Mobile-/Desktop-Layout (kompakte Kopfleiste inkl. optionalem JS-Wake-Lock-Toggle, 2-spaltiges Preset-Grid, sticky Ergebnisspalte auf Desktop, Progressbar ganz oben, `Session-Verwaltung`-Reset ohne `/workspace/output` anzufassen) und Canvas-Maskeneditor mit Auto-Sync/Restore & 2-Finger-Pinch-Zoom/Pan. Drei Tabs: **Studio (Generierung)** (**Qwen-Image-2.1** Standard/Prompt-Inpaint/Manuelles Inpainting, 7 Presets, Bulk + ZIP; **MiniMax H3 · 10Eros-Max** Turbo 8 Steps / Qualität 20 Steps, Audio-Toggle, lokaler Qwen3-VL-4B Prompt-Enhancer, 24-FPS `17k+5` bis `15 s`), **`Output-Viewer (Live)`** (5-Sek.-Auto-Refresh via `gr.Timer`) und **`Hilfe & Anleitung`** (`HELP_GUIDE_MD`).
- `tests/test_single_session.py` — Automatisierte Unit- & Statik-Tests für `SingleSessionStore`, `SingleSessionJobManager`, Anti-Feedback-Loop-Checks (`.input()` statt `.change()`) und `LF`-Prüfung auf `docker/boot.sh`
- Rollback-Sicherung: Git-Tag `pre-single-session` auf `7928eb2` (auf `origin` gepusht), zugehöriges fertiges Image `ghcr.io/richmann03/runpod-qwen-wan22:sha-7928eb2`
- `workflows/qwen_21_edit_api.json` — Gegen `/object_info` validierter API-Workflow für Qwen-Image-2.1 (MiniMax H3 wird dynamisch gegen das live `/object_info` gebaut & validiert)
- `docs/qwen21_nodes_filtered.json` — Gefilterte Node-Schemas für Qwen-Image-2.1 (niemals `docs/object_info.json` komplett laden!)
- `docs/wan22_loras_installed.md` — Historische Referenz der früheren Wan-2.2-LoRAs
- `scripts/start.sh`, `scripts/setup_qwen_wan22.sh`, `scripts/download_wan22_loras_remote.py` — Manuelle Pod-Setup-Skripte (Backup)

---

## 4. Automatisch geladene Modelle (`/workspace/ComfyUI/models/`)

- **Qwen-Image-2.1 (6 Dateien von HF, ~32.9 GB):**
  - `diffusion_models/qwen_image_2.1_bf16.safetensors` (`14.23 GB`)
  - `diffusion_models/qwen_image_2.1_int8_convrot.safetensors` (`7.26 GB`)
  - `text_encoders/qwen3vl_8b_int8_convrot.safetensors` (`9.35 GB`)
  - `vae/qwen_image_2.1_vae_bf16.safetensors` (`0.68 GB`)
  - `loras/chatrlabs-omni-lora-v0.1-bf16.safetensors` (`0.67 GB`)
  - `loras/chatrlabs-omni-turbo-8step-fp32.safetensors` (`0.67 GB`)
- **MiniMax H3 · 10Eros-Max v1.0 (6 Dateien von HF, ~76.0 GB):**
  - `diffusion_models/10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors` (`22.89 GB`, Turbo)
  - `diffusion_models/10Eros_Max_raw_v1.0_ref2va_int8.safetensors` (`20.20 GB`, Qualität ohne Turbo)
  - `text_encoders/qwen3vl_32b_h3_ultra_uncensored_heretic_int8_convrot.safetensors` (`26.36 GB` / `24.55 GiB`, `ethanfel/Qwen3-VL-32B-Ultra-Heretic-H3-ComfyUI-INT8-ConvRot`)
  - `vae/minimax_h3_video_vae_fp16.safetensors` (`5.21 GB`)
  - `vae/minimax_h3_audio_vae_fp32.safetensors` (`0.61 GB`)
  - `latent_upscale_models/minimax_h3_latent_upscaler_3d_v1_bf16.safetensors` (`0.69 GB` / `690592992 Bytes`, `Comfy-Org/MiniMax-H3`, 2-Pass 3D-Latent-Upscaler)
- **Startbild-Face-Fix ONNX (4 Dateien von HF, ~1.08 GB, `/workspace/ComfyUI/models/face_fix/`):**
  - `face_fix/det_10g.onnx` (`16923827 Bytes`, `Aitrepreneur/insightface`)
  - `face_fix/w600k_r50.onnx` (`174383860 Bytes`, `Aitrepreneur/insightface`)
  - `face_fix/inswapper_128.onnx` (`554253681 Bytes`, `Aitrepreneur/insightface`)
  - `face_fix/GFPGANv1.4.onnx` (`340256686 Bytes`, `Neus/GFPGANv1.4`)

---

## 5. Einstieg für eine neue Session

1. Zuerst `docs/SESSION_STATUS.md` lesen (nicht `docs/object_info.json` komplett laden!).
2. Per Runpod-MCP (`list-pods`) prüfen, ob noch Pods laufen.
3. Alle schreibenden/kostenpflichtigen Runpod-Calls und Remote-Befehle strikt gemäß `GEMINI.md` erst nach Freigabe ausführen.

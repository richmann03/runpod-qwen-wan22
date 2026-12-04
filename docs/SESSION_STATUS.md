# Projektstatus & Session-Handoff (`runpod-flux-inpaint`)

Stand: **2026-12-04 23:42 CET** *(Presets `nacktscanner` & `nacktscanner quality` auf `origin/main` gepusht → automatischer GHCR-Build von `ghcr.io/richmann03/runpod-qwen-wan22:v1`)*

---

## 1. Runpod-Ressourcen & laufende Kosten

| Ressource | Name | ID | Details & Status | Kosten |
| --- | --- | --- | --- | --- |
| **Custom Template** | `qwen-wan22-auto` | `7p1u24a455` | Image `ghcr.io/richmann03/runpod-qwen-wan22:v1` *(public GHCR, automatischer CI-Build bei Push auf `main`)*, Container-Disk `120 GB`, Mounts `{}` (kein Volume-Mount nötig), Ports `7860/http`, `8188/http`, `8888/http`, `22/tcp`, `startJupyter: true`, `startSsh: true`, CUDA `12.8–13.2`, Env `CIVITAI_API_KEY={{ RUNPOD_SECRET_CIVITAI_API_KEY }}`, `HF_TOKEN={{ RUNPOD_SECRET_HF_TOKEN }}` | `$0.00` *(Container-Disk beim laufenden Pod `~$0.017/hr`)* |
| **Account Secrets** | `CIVITAI_API_KEY` / `HF_TOKEN` | `00d0rqg54r` / `i7feupoosi` | Verschlüsselte Account-Secrets (`write-only`) für automatische Modell- & LoRA-Downloads | `$0.00` |
| **Network Volumes** | — | — | `0` Volumes (`flux-anatomy-vol` / `346fbhbssq` in `EU-RO-1` gelöscht) | **`$0.00/Monat`** |
| **Legacy-Template** | `flux-anatomy-inpaint` | `3821ev15kg` | Altes Volume-Template (`runpod/pytorch:2.4.0-...`), ersetzt durch `qwen-wan22-auto` (`7p1u24a455`) | `$0.00` |
| **Pod (aktuell `RUNNING`)** | `direct_amber_dove` | `hwtw0aocqtd0me` | `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`US-NC-3`, Secure Cloud, Host-CUDA `13.2`, Container-Disk `120 GB`, Template `7p1u24a455`, Presets `nacktscanner` & `nacktscanner quality` bewusst noch nicht live auf diesen Pod deployed) — in neuer Session immer per `list-pods` prüfen! | **`$2.69/hr`** *(+ `~$0.017/hr` Disk solange aktiv)* |

### Selbststart im Browser (ohne Antigravity & ohne Network Volume)
1. **https://console.runpod.io/deploy** öffnen (`Network Volume` leer lassen).
2. Oben rechts **Change Template → My templates → `qwen-wan22-auto`** (`7p1u24a455`) wählen.
3. **Beliebige verfügbare GPU ≥ 32 GB VRAM** wählen (günstige Basis: `NVIDIA A40`; deutlich schneller: `NVIDIA L40`, `L40S`, `RTX 6000 Ada` oder `RTX 5090`). `Total disk: 120 GB` ist bereits gesetzt, keine Mount-Warnung → **Deploy Pod**.
4. **Gesamtstartzeit ca. 4–8 Minuten** (1–3 Min. Image-Pull/Boot, 3–5 Min. Auto-Download nach `/workspace/ComfyUI/models/`, 20–30 Sek. Start von ComfyUI `8188` + Gradio `7860`; beim ersten Auto-Maske-Lauf einmalig +20–40 Sek. für Florence-2/SAM2).
5. Unter **Connect** öffnen: **Port `7860`** (Gradio Web-UI), **Port `8188`** (ComfyUI), **Port `8888`** (JupyterLab).
6. **Terminate statt Stop:** Da bewusst kein Network Volume (`mounts: {}`) gemountet wird, setzt **Stop** die `120 GB` Container-Disk ohnehin zurück und bindet den Pod fest an eine Host-GPU. Deshalb zuerst gewünschte Outputs herunterladen, danach **Pods → Terminate** → sofort **`$0.00/hr`** und **`$0.00/Monat`**.

---

## 2. GitHub, Custom Image & Container-Struktur

- **GitHub-Repository:** `https://github.com/richmann03/runpod-qwen-wan22` (Branch `main`)
- **GitHub Actions CI:** `.github/workflows/build-image.yml` → baut `linux/amd64` und pusht nach `ghcr.io/richmann03/runpod-qwen-wan22:v1`
- **Container-Layout (im Image unter `/opt`, Modelle/Outputs auf `/workspace`):**
  - `/opt/uv`, `/opt/python` (Python `3.11`), `/opt/venv` (`torch==2.11.0+cu128`, `gradio>=5.0.0`, `huggingface_hub`, `hf_xet`)
  - `/opt/ComfyUI` inkl. `ComfyUI-Manager`, `rgthree-comfy`, `ComfyUI-Florence2` und `ComfyUI-segment-anything-2`
  - `/opt/app/webui/app.py`, `/opt/app/workflows/{qwen_21_edit_api.json,qwen_21_contour_inpaint_api.json,wan22_i2v_api.json}`
  - `/opt/app/{download_models.py,boot.sh,entrypoint.sh}` (`entrypoint.sh` startet `boot.sh &` und `exec /start.sh` für SSH & JupyterLab; `boot.sh` legt u. a. `/workspace/ComfyUI/models/{LLM,sam2}` an)
  - Symlinks beim Boot: `/opt/ComfyUI/{models,output,input}` → `/workspace/ComfyUI/models`, `/workspace/output`, `/workspace/input`

---

## 3. Lokale Dateien (`c:\Users\richa\Projekte\runpod-flux-inpaint`)

- `GEMINI.md` — Verbindliche Projektregeln **(a)** bis **(g)**
- `Dockerfile`, `.dockerignore`, `.github/workflows/build-image.yml` — Image-Rezept & GHCR-Pipeline
- `docker/download_models.py`, `docker/boot.sh`, `docker/entrypoint.sh` — Auto-Download & Container-Start (`LF`)
- `webui/app.py` — Gradio Studio (`7860`) mit zwei Tabs: **Studio (Generierung)** für **Qwen-Image-2.1 (Bild-Edit / T2I)** (inkl. nicht-destruktivem `Turbo-Modus (8 Steps)`-Schalter, `Denoising Strength`-Regler mit automatischem Img2Img-Pfad `< 0.99` via `ImageScale` + `VAEEncode` vs. nativem Edit/T2I `1.00`, Preset `Max-Qualität` mit BF16, Omni `0.80`, 26 Steps, CFG `3.5`, CFGNorm `1.0`, `res_multistep`/`simple`, Auflösung `1280`, Fotorealismus-Boost aus, `2` Varianten & vorbelegtem `<image1>`-Prompt, Preset `turbonu` mit BF16, 8 Steps, CFG 1.0, Omni + 8-Step Turbo `1.0`, `euler`/`simple`, `5` Varianten, `<image1>`-Auto-Prompt, Preset `nacktscanner` mit BF16, 8 Steps, CFG `1.0`, Omni + 8-Step Turbo `1.0`, `euler`/`simple`, Auflösung `1280`, `2` Varianten, Fotorealismus-Boost an & Semi-Sheer/BH-Auto-Prompt, Preset `nacktscanner quality` mit BF16, 26 Steps, CFG `5.0`, CFGNorm `1.0`, Omni `1.0`, `res_multistep`/`simple`, Auflösung `1280`, `2` Varianten, Fotorealismus-Boost aus & Semi-Sheer/BH-Auto-Prompt sowie Bulk-Stapelverarbeitung mehrerer Bilder inkl. ZIP-Download), **Qwen-Image-2.1 (Kontur- & Falten-Inpaint)** (paralleler Masken-Umschalter + nicht-destruktiver `Turbo-Modus (8 Steps)`-Schalter inkl. `1280px` + 8 Inpaint-Presets als `gr.Dropdown`, inkl. `6. Stoff-Konturen & Falten (Haut darunter)` & `7. Stoff-Konturen & Falten (Unterkleidung darunter)`) und **Wan 2.2 I2V 14B (Bild → Video)** inkl. echtem Sofort-Abbruch (`POST /interrupt` + `POST /queue {"clear": true}` über **`Sofort stoppen (ComfyUI)`** und modellspezifische **Sofort abbrechen**-Buttons für Qwen Edit, Kontur-Inpaint, Auto-Maske & Wan 2.2 I2V), Live-Fortschrittsbalken + ETA (`/ws`), `latest_result_out` Direkt-PNG-Ausgabe und Gradio-6-`ImageEditor`-Workaround — sowie zweitem Tab **`Output-Viewer (Live)`** (`queue=False`, 5-Sek.-Auto-Refresh via `gr.Timer` für `/workspace/output`, Filter, Großansicht + Metadaten, Video-Vorschau, ZIP-Export & `allowed_paths`).
- `workflows/qwen_21_edit_api.json`, `workflows/qwen_21_contour_inpaint_api.json`, `workflows/wan22_i2v_api.json` — Gegen `/object_info` validierte API-Workflows
- `docs/qwen21_nodes_filtered.json` — Gefilterte Node-Schemas für Qwen-Image-2.1 (niemals `docs/object_info.json` komplett laden!)
- `docs/wan22_loras_installed.md` — Übersicht & Stärke-Budgets der 5 kuratierten Wan-2.2-LoRAs
- `scripts/start.sh`, `scripts/setup_qwen_wan22.sh`, `scripts/download_wan22_loras_remote.py` — Manuelle Pod-Setup-Skripte (Backup)

---

## 4. Automatisch geladene Modelle (`/workspace/ComfyUI/models/`)

- **Qwen-Image-2.1 (6 Dateien von HF):**
  - `diffusion_models/qwen_image_2.1_bf16.safetensors` (`14.23 GB`)
  - `diffusion_models/qwen_image_2.1_int8_convrot.safetensors` (`7.26 GB`)
  - `text_encoders/qwen3vl_8b_int8_convrot.safetensors` (`9.35 GB`)
  - `vae/qwen_image_2.1_vae_bf16.safetensors` (`0.68 GB`)
  - `loras/chatrlabs-omni-lora-v0.1-bf16.safetensors` (`0.67 GB`)
  - `loras/chatrlabs-omni-turbo-8step-fp32.safetensors` (`0.67 GB`)
- **Wan 2.2 I2V 14B FP8 (6 Dateien von HF):**
  - `diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors` (`14.29 GB`)
  - `diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors` (`14.29 GB`)
  - `text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors` (`6.74 GB`)
  - `vae/wan_2.1_vae.safetensors` (`0.25 GB`)
  - `loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors` (`1.23 GB`)
  - `loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors` (`1.23 GB`)
- **5 kuratierte Wan-2.2-Civitai-LoRAs (`loras/wan22/{high,low}/`):**
  - `wan22/high/DR34ML4Y_I2V_14B_HIGH_V2.safetensors`, `wan22/high/BounceHighWan2_2.safetensors`
  - `wan22/low/DR34ML4Y_I2V_14B_LOW_V2.safetensors`, `wan22/low/Wan2.2-I2V-Low-MysticXXX.safetensors`, `wan22/low/W25_Realistic_I2V_LOW_v2.safetensors`

---

## 5. Einstieg für eine neue Session

1. Zuerst `docs/SESSION_STATUS.md` lesen (nicht `docs/object_info.json` komplett laden!).
2. Per Runpod-MCP (`list-pods`) prüfen, ob noch Pods laufen.
3. Alle schreibenden/kostenpflichtigen Runpod-Calls und Remote-Befehle strikt gemäß `GEMINI.md` erst nach Freigabe ausführen.

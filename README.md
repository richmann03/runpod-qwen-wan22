# Runpod Qwen-Image-2.1 & Wan 2.2 I2V 14B Studio

Persistentes ComfyUI- + Gradio-Web-UI-Setup auf einem Runpod Network Volume (`/workspace`) für:
1. **Qwen-Image-2.1** (fotorealistisches Bild-Editing, Multi-Referenz-Editing und Text-to-Image, BF16 & INT8, inkl. Uncensored Omni LoRA & 8-Step Turbo LoRA)
2. **Wan 2.2 I2V 14B FP8** (Image-to-Video mit 4-Step Lightning-Modus oder 20-Step Qualitätsmodus, direkter 1-Klick-Übergabe aus Qwen-Image-2.1 und H.264-MP4-Ausgabe)

---

## 1. Runpod-Infrastruktur

| Ressource | Name | ID | Konfiguration | Kosten |
| --- | --- | --- | --- | --- |
| **Network Volume** | `flux-anatomy-vol` | `346fbhbssq` | `EU-RO-1`, `120 GB`, `STANDARD`, Mount `/workspace` (Belegung ~81 GB) | ~`$8.40/Monat` (`~$0.07/GB/Mo`) |
| **Custom Template** | `flux-anatomy-inpaint` | `3821ev15kg` | Image `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04`, Container-Disk `20 GB`, CUDA `12.8–13.2`, Ports `7860/http`, `8188/http`, `8888/http`, `22/tcp`, `startJupyter: true`, `startSsh: true` | `$0.00` |
| **Template-Autostart** | — | — | `rm -f /workspace/logs/*.pid; [ -x /workspace/start.sh ] && /workspace/start.sh & exec /start.sh` | — |

### Pod selbstständig im Browser starten (`https://console.runpod.io`)
1. **Storage → Network Volumes → `flux-anatomy-vol` (`346fbhbssq`) → Deploy**
2. **GPU in `EU-RO-1` wählen:**
   - **32 GB+ VRAM (empfohlen für Qwen BF16 + Wan 2.2):** `RTX PRO 4500` (~`$0.72/hr`) oder `RTX 5090`
   - **24 GB VRAM (Qwen INT8 + Wan 2.2):** `RTX PRO 4000` (~`$0.57/hr`), `RTX 4090` (~`$0.89/hr`), `L4`
3. **Wichtig:** Oben auf **Change Template → My Templates → `flux-anatomy-inpaint` (`3821ev15kg`)** umstellen (Runpod setzt sonst auf das Standard-PyTorch-Template zurück).
4. **Deploy On-Demand** klicken.
5. Nach Status **Running** ca. **2–3 Minuten** warten (ComfyUI lädt `/workspace/venv` vom Volume und startet erst danach automatisch die Gradio Web-UI).
6. Im Pod auf **Connect** klicken:
   - **Port `7860` (HTTP):** Gradio Studio Web-UI *(bei `502` noch 30 s warten und `F5` drücken)*
   - **Port `8188` (HTTP):** ComfyUI direkt
   - **Port `8888` (HTTP):** JupyterLab (z. B. zum Hochladen neuer LoRAs)
7. **Nach der Nutzung:** Unter **Pods → Terminate** beenden → GPU-Kosten stoppen sofort (`$0.00/hr`), alle Daten auf `/workspace` bleiben erhalten.

---

## 2. Projekt- & Server-Struktur

| Lokal (`runpod-flux-inpaint/`) | Auf dem Pod (`/workspace/`) | Zweck |
| --- | --- | --- |
| `webui/app.py` | `/workspace/webui/app.py` | Gradio Web-UI (Port `7860`), Modell-Umschalter, VRAM-`/free`, Presets, Qwen→Wan-Übergabe |
| `workflows/qwen_21_edit_api.json` | `/workspace/workflows/qwen_21_edit_api.json` | ComfyUI-API-Workflow für Qwen-Image-2.1 |
| `workflows/wan22_i2v_api.json` | `/workspace/workflows/wan22_i2v_api.json` | ComfyUI-API-Workflow für Wan 2.2 I2V 14B |
| `scripts/start.sh` | `/workspace/start.sh` | Startet ComfyUI (`8188`), wartet auf Readiness, startet Gradio (`7860`) und JupyterLab (`8888`) |
| `scripts/bootstrap_volume.sh` | `/workspace/bootstrap_volume.sh` | Initiales Volume-Setup (`uv`, Python `3.11`, `/workspace/venv` mit `torch 2.11+cu128`, ComfyUI) |
| `docs/qwen21_nodes_filtered.json` | `/workspace/docs/qwen21_nodes_filtered.json` | Gefilterte `/object_info`-Node-Schemas (Qwen) |
| — | `/workspace/docs/wan22_nodes_filtered.json` | Gefilterte `/object_info`-Node-Schemas (Wan 2.2) |
| — | `/workspace/logs/` | `start.log`, `comfyui.log`, `webui.log`, `*.pid` |

> **ComfyUI-Stand:** `/workspace/ComfyUI` auf Commit `e3ab66c` (alle Qwen-2.1- und Wan-2.2-Nodes sind nativ enthalten).

---

## 3. Installierte Modelle (`/workspace/ComfyUI/models/`)

### Qwen-Image-2.1 (~31 GB)
| Ordner | Datei | Größe | Quelle (Hugging Face) |
| --- | --- | ---: | --- |
| `diffusion_models/` | `qwen_image_2.1_bf16.safetensors` | 14.23 GB | `Comfy-Org/Qwen-Image-2.1` |
| `diffusion_models/` | `qwen_image_2.1_int8_convrot.safetensors` | 7.26 GB | `Comfy-Org/Qwen-Image-2.1` |
| `text_encoders/` | `qwen3vl_8b_int8_convrot.safetensors` | 9.35 GB | `Comfy-Org/Qwen-Image-2.1` |
| `vae/` | `qwen_image_2.1_vae_bf16.safetensors` | 0.68 GB | `Comfy-Org/Qwen-Image-2.1` |
| `loras/` | `chatrlabs-omni-lora-v0.1-bf16.safetensors` | 0.67 GB | `chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1` |
| `loras/` | `chatrlabs-omni-turbo-8step-fp32.safetensors` | 0.67 GB | `chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1` |

### Wan 2.2 I2V 14B FP8 (~38 GB)
| Ordner | Datei | Größe | Quelle (Hugging Face) |
| --- | --- | ---: | --- |
| `diffusion_models/` | `wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors` | 14.29 GB | `Comfy-Org/Wan_2.2_ComfyUI_Repackaged` |
| `diffusion_models/` | `wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors` | 14.29 GB | `Comfy-Org/Wan_2.2_ComfyUI_Repackaged` |
| `text_encoders/` | `umt5_xxl_fp8_e4m3fn_scaled.safetensors` | 6.74 GB | `Comfy-Org/Wan_2.2_ComfyUI_Repackaged` |
| `vae/` | `wan_2.1_vae.safetensors` | 0.25 GB | `Comfy-Org/Wan_2.2_ComfyUI_Repackaged` |
| `loras/` | `wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors` | 1.23 GB | `Comfy-Org/Wan_2.2_ComfyUI_Repackaged` |
| `loras/` | `wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors` | 1.23 GB | `Comfy-Org/Wan_2.2_ComfyUI_Repackaged` |

---

## 4. Workflows, Presets & Settings

### VRAM-Management (24-GB- & 32-GB-sicher)
- Bei jedem Wechsel zwischen **Qwen-Image-2.1** und **Wan 2.2 I2V** sowie zwischen **BF16** und **INT8** ruft `webui/app.py` automatisch `POST http://127.0.0.1:8188/free` mit `{"unload_models": true, "free_memory": true}` auf.
- Qwen-LoRAs laufen mit `strength_clip = 0.0`, damit der 9-GB-Qwen3-VL-Encoder nicht im RAM/VRAM dupliziert wird.

### Qwen-Image-2.1 (`workflows/qwen_21_edit_api.json`)
- **Node-Kette:** `UNETLoader` (`weight_dtype: "default"`) → `LoraLoader` (dynamisch verkettet) → `QwenImage21Cache` (`device: "auto"`) → `CFGNorm` (`strength: 1.0`, nur aktiv bei `CFG > 1.0`) → `KSampler` → `VAEDecode` → `SaveImage`.
- **Conditioning:** `CLIPLoader` (`type: "qwen_image"`) + `VAELoader` + `LoadImage` → `TextEncodeQwenImage21` (Autogrow-Inputs `images.image_1`, optional `images.image_2` für Multi-Referenz-Edits; Output `[2]` liefert das exakte 64-Kanal-Latent passend zum Seitenverhältnis von `<image1>`).
- **Empfohlene Presets in der Web-UI:**
  - **Max-Qualität (Standard):** `qwen_image_2.1_bf16`, `chatrlabs-omni-lora` (`0.80`), `35 Steps`, `CFG 3.5`, `CFGNorm 1.0`, `res_multistep` / `beta`, Auflösung `0` (Originalgröße), **Fotorealismus-Boost an**.
  - **Turbo Realismus (~6× schneller):** `qwen_image_2.1_bf16` (oder `int8_convrot`), `chatrlabs-omni-lora` (`1.0`) + `chatrlabs-omni-turbo-8step` (`1.0`), `8 Steps`, `CFG 1.0` (`CFGNorm` automatisch aus), `euler` / `simple`, Auflösung `0`, **Fotorealismus-Boost an**.
- **Fotorealismus-Boost:** Ergänzt automatisch natürliche Hautporen-/Filmgrain-Cues im Prompt und hinterlegt den Anti-Plastik-Negativ-Prompt (`plastic skin, waxy skin, airbrushed, ...`).

### Wan 2.2 I2V 14B (`workflows/wan22_i2v_api.json`)
- **Node-Kette (Dual-Expert MoE):**
  - High-Noise-Pfad: `UNETLoader (high_noise)` → optional `LoraLoaderModelOnly (lightning_high)` → optional Zusatz-LoRA → `ModelSamplingSD3 (shift=5.0)` → `KSamplerAdvanced` Pass 1 (`add_noise=enable`, `return_with_leftover_noise=enable`)
  - Low-Noise-Pfad: `UNETLoader (low_noise)` → optional `LoraLoaderModelOnly (lightning_low)` → optional Zusatz-LoRA → `ModelSamplingSD3 (shift=5.0)` → `KSamplerAdvanced` Pass 2 (`add_noise=disable`, `return_with_leftover_noise=disable`)
  - Video-Ausgabe: `WanImageToVideo` → `VAEDecode` → `CreateVideo (16 FPS)` → `SaveVideo` (`format: "mp4"`, `format.codec: "h264"`).
- **Modi in der Web-UI:**
  - **Lightning 4-Step (Standard):** `4 Steps` (Split `0→2` / `2→4`), `CFG 1.0`, ~60–90 s pro 5-Sekunden-Clip.
  - **Qualität 20-Step:** ohne Lightning-LoRAs, `20 Steps` (Split `0→10` / `10→20`), `CFG 3.5`, ~6–8 Min.
- **Auflösung & Dauer:** `Auto 480p` / `Auto 720p` erhalten das Seitenverhältnis des Startbilds (auf Vielfache von 16 gerundet); Dauer `2.0–5.0 s` wird automatisch auf `4k + 1` Frames bei `16 FPS` gerundet (`81` Frames = 5 s).
- **Qwen → Wan Übergabe:** Button **`Letztes Qwen-Bild → Wan 2.2 I2V übernehmen`** lädt das letzte Qwen-Ergebnis direkt als Startbild, leert VRAM per `/free` und wechselt in den Video-Modus.

---

## 5. Änderungen, neue LoRAs & Deployment

### Neue LoRAs hinzufügen
1. `.safetensors`-Datei per JupyterLab (Port `8888`) oder `curl -fL` (`.part` + `mv`) in `/workspace/ComfyUI/models/loras/` ablegen.
2. In der Web-UI auf **LoRAs aktualisieren** klicken — kein Neustart nötig.

### Code oder Workflows ändern & deployen
1. Lokal in `webui/app.py` oder `workflows/*.json` anpassen und Syntax prüfen:
   ```powershell
   python -m py_compile webui/app.py
   ```
2. Per `scp` auf den laufenden Pod übertragen (SSH-Host & Port stehen im Pod unter **Connect → SSH over exposed TCP**):
   ```powershell
   scp -P <PORT> webui/app.py root@<HOST>:/workspace/webui/app.py
   scp -P <PORT> workflows/qwen_21_edit_api.json root@<HOST>:/workspace/workflows/qwen_21_edit_api.json
   scp -P <PORT> workflows/wan22_i2v_api.json root@<HOST>:/workspace/workflows/wan22_i2v_api.json
   ```
3. Nur die Gradio Web-UI auf dem Pod neu starten (ComfyUI läuft weiter):
   ```bash
   kill "$(cat /workspace/logs/webui.pid)" && rm -f /workspace/logs/webui.pid && /workspace/start.sh
   ```

# Projektstatus & Session-Handoff (`runpod-flux-inpaint`)

Stand: **2026-12-01 08:40 CET**

---

## 1. Runpod-Ressourcen & laufende Kosten

| Ressource | Name | ID | Details & Status | Kosten |
| --- | --- | --- | --- | --- |
| **Network Volume** | `flux-anatomy-vol` | `346fbhbssq` | `EU-RO-1` (`EUROPE`), **`120 GB`** (vergrößert von 70 GB), `STANDARD` | `~$0.07/GB/Mo` (≈ **`~$8.40/Monat`**, läuft bis zur Löschung) |
| **Custom Template** | `flux-anatomy-inpaint` | `3821ev15kg` | `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04`, Disk `20 GB`, Ports `7860/http`, `8188/http`, `8888/http`, `22/tcp`, `startJupyter: true`, `startSsh: true`, `allowedCudaVersions: ["12.8","12.9","13.0","13.1","13.2"]`, Autostart `rm -f /workspace/logs/*.pid; [ -x /workspace/start.sh ] && /workspace/start.sh & exec /start.sh` | `$0.00` |
| **Aktueller Pod (Stand 08:40)** | `qwen-wan22-pod` | `97zxjf2uk5plql` | `NVIDIA RTX PRO 4500 Blackwell` (32 GB), `EU-RO-1`, Host-CUDA `13.2` — in neuer Session per `list-pods` prüfen! | **`$0.72/hr`** solange aktiv |

### Start im Browser ohne Antigravity (Runpod-Console)
1. **Storage → Network Volumes → `flux-anatomy-vol` (`346fbhbssq`) → Deploy**
2. GPU in **`EU-RO-1`** wählen:
   - Für **Qwen-Image-2.1 BF16** + **Wan 2.2 I2V 14B**: **`RTX PRO 4500` (32 GB)** (oder `RTX 5090`)
   - Für **Qwen-Image-2.1 INT8** + **Wan 2.2 I2V 14B**: 24-GB-GPU (`RTX PRO 4000`, `RTX 4090`, `L4`)
3. **Wichtig:** Oben auf **Change Template → My Templates → `flux-anatomy-inpaint`** (`3821ev15kg`) umstellen (Runpod setzt sonst auf das Standard-PyTorch-Template zurück).
4. **Deploy On-Demand** klicken, nach **Running** ca. **2–3 Minuten** warten (ComfyUI lädt `/workspace/venv` vom Volume und startet danach automatisch die Gradio Web-UI).
5. Unter **Connect** öffnen: **Port `7860`** (Gradio Web-UI), **Port `8188`** (ComfyUI), **Port `8888`** (JupyterLab).
6. Nach Nutzung Pod unter **Pods → Terminate** beenden (`flux-anatomy-vol` bleibt vollständig erhalten).

---

## 2. Lokale Dateien (`c:\Users\richa\Projekte\runpod-flux-inpaint`)

- `GEMINI.md` — Verbindliche Projektregeln **(a)** bis **(g)**
- `workflows/qwen_21_edit_api.json` — Validierter API-Workflow für Qwen-Image-2.1 (BF16/INT8, `LoraLoader` mit `strength_clip=0.0`, `QwenImage21Cache`, `CFGNorm`, `TextEncodeQwenImage21` mit Autogrow `images.image_1`/`images.image_2`, `KSampler`, `VAEDecode`, `SaveImage`)
- `workflows/wan22_i2v_api.json` — Validierter Dual-Expert-API-Workflow für Wan 2.2 I2V 14B FP8 (High-Noise + Low-Noise `UNETLoader` + optionale 4-Step Lightning `LoraLoaderModelOnly`, `ModelSamplingSD3` Shift `5.0`, `WanImageToVideo`, 2× `KSamplerAdvanced`, `VAEDecode`, `CreateVideo` 16 FPS, `SaveVideo` H.264 MP4)
- `webui/app.py` — Gradio Studio für **Qwen-Image-2.1 (Bild-Edit / T2I)** (Standard beim Start) und **Wan 2.2 I2V 14B (Bild → Video)**:
  - FLUX.1-Fill komplett entfernt
  - Automatischer VRAM-Unload per `POST http://127.0.0.1:8188/free` (`{"unload_models": true, "free_memory": true}`) bei jedem Modell- und UNET-Wechsel
  - Qwen-Panel: BF16/INT8-Dropdown, **Fotorealismus-Boost** (Hautporen-/Filmgrain-Cues + Anti-Plastik-Negativ-Prompt), 1-Klick-Presets (**Turbo 8-Step CFG 1.0** vs. **Max-Qualität 35-Step CFG 3.5 + CFGNorm 1.0**), Sampler/Scheduler (`res_multistep`/`beta` etc.), 2 LoRA-Slots, optionales 2. Referenzbild (`<image2>`)
  - 1-Klick-Button **`Letztes Qwen-Bild → Wan 2.2 I2V übernehmen`**
  - Wan-2.2-Panel: `Lightning 4-Step` (~60–90 s, CFG `1.0`) vs. `Qualität 20-Step` (CFG `3.5`), Dauer `2.0–5.0 s`, seitenverhältniserhaltende Auflösung (`Auto 480p` / `Auto 720p` / Fixformate), `gr.Video`-Player (H.264 MP4), optionale High-/Low-Noise-Zusatz-LoRAs
- `docs/qwen21_nodes_filtered.json` — Gefilterte Node-Schemas für Qwen-Image-2.1 (niemals `docs/object_info.json` komplett lesen!)
- `scripts/start.sh` (`LF`) — Autostart für ComfyUI (`8188`), Gradio Web-UI (`7860`) und JupyterLab (`8888`)

---

## 3. Deployed State auf `/workspace` (Volume `346fbhbssq`, `120 GB`, Belegung ~81 GB)

- **ComfyUI:** Commit `e3ab66c` (nativ mit `TextEncodeQwenImage21`, `QwenImage21Cache`, `CFGNorm`, `WanImageToVideo`, `CreateVideo`, `SaveVideo`)
- **Synchronisiert auf `/workspace`:**
  - `/workspace/start.sh`, `/workspace/webui/app.py`
  - `/workspace/workflows/qwen_21_edit_api.json`, `/workspace/workflows/wan22_i2v_api.json`
  - `/workspace/docs/qwen21_nodes_filtered.json`, `/workspace/docs/wan22_nodes_filtered.json`
- **Installierte Modelle (`/workspace/ComfyUI/models/`) — FLUX vollständig gelöscht:**
  - **Qwen-Image-2.1:**
    - `diffusion_models/qwen_image_2.1_bf16.safetensors` (`14.23 GB`)
    - `diffusion_models/qwen_image_2.1_int8_convrot.safetensors` (`7.26 GB`)
    - `text_encoders/qwen3vl_8b_int8_convrot.safetensors` (`9.35 GB`)
    - `vae/qwen_image_2.1_vae_bf16.safetensors` (`0.68 GB`)
    - `loras/chatrlabs-omni-lora-v0.1-bf16.safetensors` (`0.67 GB`)
    - `loras/chatrlabs-omni-turbo-8step-fp32.safetensors` (`0.67 GB`)
  - **Wan 2.2 I2V 14B FP8:**
    - `diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors` (`14.29 GB`)
    - `diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors` (`14.29 GB`)
    - `text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors` (`6.74 GB`)
    - `vae/wan_2.1_vae.safetensors` (`0.25 GB`)
    - `loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors` (`1.23 GB`)
    - `loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors` (`1.23 GB`)

---

## 4. Einstieg für eine neue Session

1. Zuerst `docs/SESSION_STATUS.md` lesen (nicht `docs/object_info.json` komplett laden!).
2. Per Runpod-MCP (`list-pods`) prüfen, ob Pod `97zxjf2uk5plql` noch läuft.
3. Alle schreibenden/kostenpflichtigen Runpod-Calls und Remote-Befehle strikt gemäß `GEMINI.md` erst nach Freigabe ausführen.

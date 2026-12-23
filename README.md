# Runpod Qwen-Image-2.1 & MiniMax H3 · 10Eros-Max Studio

Persistentes Image- & Auto-Download-Setup (ohne Network Volume) für Runpod mit ComfyUI + Gradio-Web-UI für:
1. **Qwen-Image-2.1** (fotorealistisches Bild-Editing, integriertes Inpainting per Prompt via Florence-2 + SAM2 sowie manuelles Inpainting per Pinsel/Masken-Upload, Multi-Referenz-Editing und Text-to-Image, BF16 & INT8, inkl. Uncensored Omni LoRA & 8-Step Turbo LoRA)
2. **MiniMax H3 · 10Eros-Max v1.0** (Image-to-Video + nativer Stereo-Ton mit **⚡ Turbo** (`10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ`, 8 Steps) und **🎬 Qualität** (`10Eros_Max_raw_v1.0_ref2va_int8`, 20 Steps ohne Turbo), optionalem First-Last-Frame-Endbild, direkter 1-Klick-Übergabe aus Qwen-Image-2.1 und H.264-MP4-Ausgabe)

---

## 1. Runpod-Infrastruktur (ohne Network Volume)

| Ressource | Name | ID | Konfiguration | Kosten |
| --- | --- | --- | --- | --- |
| **Custom Template** | `qwen-wan22-auto` | `7p1u24a455` | Image `ghcr.io/richmann03/runpod-qwen-wan22:v2`, Container-Disk `160 GB`, Mounts `{}`, CUDA `12.8–13.2`, Ports `7860/http`, `8188/http`, `8888/http`, `22/tcp`, `startJupyter: true`, `startSsh: true`, Env `CIVITAI_API_KEY={{ RUNPOD_SECRET_CIVITAI_API_KEY }}`, `HF_TOKEN={{ RUNPOD_SECRET_HF_TOKEN }}` | `$0.00` *(Disk beim laufenden Pod `~$0.022/hr`)* |
| **Account Secrets** | `CIVITAI_API_KEY`, `HF_TOKEN` | `00d0rqg54r`, `i7feupoosi` | Verschlüsselte Runpod-Secrets für automatische Downloads | `$0.00` |
| **Network Volumes** | — | — | Keine benötigt (`$0.00/Monat` Fixkosten) | `$0.00/Mo` |

### Pod selbstständig im Browser starten (`https://console.runpod.io`)
1. **Pods → Deploy** öffnen (`Network Volume` leer lassen).
2. Oben auf **Change Template → My templates → `qwen-wan22-auto` (`7p1u24a455`)** umstellen.
3. **Beliebige GPU ≥ 32 GB VRAM** in einem beliebigen Data Center wählen (empfohlen: **`RTX 5090`**, `RTX PRO 6000`, `RTX 6000 Ada`, `L40S` oder `A40` — der `INT8 ConvRot`-Text-Encoder von MiniMax H3 läuft nativ auf Blackwell, Ada und Ampere ohne NVFP4-Zwang). `Total disk: 160 GB` ist bereits vorkonfiguriert.
   - **Günstig (Basis):** `NVIDIA A40` (`48 GB`, ~$0.59/hr Secure / ~$0.35/hr Community).
   - **Empfohlen (Blackwell / Speed):** **`RTX 5090`** (`32 GB`, ~$1.39/hr Secure / ~$0.69/hr Community, bestes Tempo/€) oder `NVIDIA L40S` / `RTX 6000 Ada` (`48 GB`).
4. **Deploy Pod** klicken.
5. **Gesamtstartzeit ca. 10–15 Minuten** (1–3 Min. Image-Pull & Container-Boot, automatischer Download von ca. 108 GB nach `/workspace/ComfyUI/models/` — Fortschritt in `/workspace/logs/download.log`, 20–30 Sek. Start von ComfyUI `8188` + Gradio `7860`). Beim allerersten Einsatz der Auto-Maske auf einem frischen Pod werden Florence-2 und SAM2 einmalig nachgeladen (+20–40 Sek.).
6. Im Pod auf **Connect** klicken:
   - **Port `7860` (HTTP):** Gradio Studio Web-UI *(während des Modell-Downloads zunächst `502`, nach Abschluss einfach `F5` drücken)*
   - **Port `8188` (HTTP):** ComfyUI direkt
   - **Port `8888` (HTTP):** JupyterLab (z. B. zum Herunterladen aus `/workspace/output` oder Hochladen eigener LoRAs)
7. **Terminate statt Stop:** Da bewusst kein Network Volume (`mounts: {}`) verwendet wird, setzt **Stop** die `160 GB` Container-Disk ohnehin zurück und bindet den Pod fest an eine einzelne Host-GPU. Nach der Nutzung gewünschte Outputs herunterladen und den Pod über **Pods → Terminate** beenden → laufende Kosten stoppen sofort auf **`$0.00/hr`** und **`$0.00/Monat`**.

---

## 2. Projekt- & Container-Struktur

| Lokal (`runpod-flux-inpaint/`) | Im Container (`/opt/` & `/workspace/`) | Zweck |
| --- | --- | --- |
| `Dockerfile` / `.dockerignore` | `/opt/uv`, `/opt/python`, `/opt/venv`, `/opt/ComfyUI` | Python `3.11`, `torch 2.11+cu128`, ComfyUI, `ComfyUI-Manager`, `rgthree-comfy`, `ComfyUI-Florence2`, `ComfyUI-segment-anything-2` |
| `.github/workflows/build-image.yml` | — | Baut automatisch `ghcr.io/richmann03/runpod-qwen-wan22:v2` (`linux/amd64`) bei Push auf `main` |
| `docker/entrypoint.sh` & `docker/boot.sh` | `/opt/app/entrypoint.sh`, `/opt/app/boot.sh` | Startet SSH/Jupyter (`/start.sh`), legt `/workspace/ComfyUI/models/{...,LLM,sam2}` an, verlinkt `/opt/ComfyUI/{models,output,input}` → `/workspace/`, startet Auto-Download, ComfyUI (`8188`) & Gradio (`7860`) |
| `docker/download_models.py` | `/opt/app/download_models.py` | Atomarer HF-Download für Qwen-Image-2.1 & MiniMax H3 (abschaltbar per `DOWNLOAD_QWEN=0` / `DOWNLOAD_H3=0` / `DOWNLOAD_H3_RAW=0`) |
| `webui/app.py` | `/opt/app/webui/app.py` | Gradio Web-UI (Port `7860`): drei Tabs (**Studio (Generierung)**, **Output-Viewer (Live)** für `/workspace/output` alle 5 s ohne Queue-Blockade, **Hilfe & Anleitung** mit Erklärungen für alle Knöpfe & Regler), geführte Schritt-für-Schritt-UI, Modell-Umschalter (`Qwen-Image-2.1` & `MiniMax H3 · 10Eros-Max` inkl. **⚡ Turbo** & **🎬 Qualität**), globaler & modellspezifischer Sofort-Abbruch (`POST /interrupt` + `POST /queue {"clear": true}`), VRAM-`/free`, `Denoising Strength`-Regler, Presets, Bulk-Stapelverarbeitung, integriertes Prompt-/Manuelles Inpainting, Live-Fortschrittsbalken + ETA (`/ws`), Qwen→H3-Übergabe |
| `workflows/qwen_21_edit_api.json` | `/opt/app/workflows/qwen_21_edit_api.json` | ComfyUI-API-Workflow für Qwen-Image-2.1 (Basis für Edit, T2I & Inpainting) |
| `docs/qwen21_nodes_filtered.json` | — | Gefilterte `/object_info`-Node-Schemas (Qwen) |
| — | `/workspace/logs/` | `start.log`, `download.log`, `comfyui.log`, `webui.log`, `*.pid` |

---

## 3. Installierte Modelle (`/workspace/ComfyUI/models/`)

### Qwen-Image-2.1 (~32.9 GB)
| Ordner | Datei | Größe | Quelle (Hugging Face) |
| --- | --- | ---: | --- |
| `diffusion_models/` | `qwen_image_2.1_bf16.safetensors` | 14.23 GB | `Comfy-Org/Qwen-Image-2.1` |
| `diffusion_models/` | `qwen_image_2.1_int8_convrot.safetensors` | 7.26 GB | `Comfy-Org/Qwen-Image-2.1` |
| `text_encoders/` | `qwen3vl_8b_int8_convrot.safetensors` | 9.35 GB | `Comfy-Org/Qwen-Image-2.1` |
| `vae/` | `qwen_image_2.1_vae_bf16.safetensors` | 0.68 GB | `Comfy-Org/Qwen-Image-2.1` |
| `loras/` | `chatrlabs-omni-lora-v0.1-bf16.safetensors` | 0.67 GB | `chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1` |
| `loras/` | `chatrlabs-omni-turbo-8step-fp32.safetensors` | 0.67 GB | `chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1` |

### MiniMax H3 · 10Eros-Max v1.0 (~76.0 GB)
| Ordner | Datei | Größe | Quelle (Hugging Face) |
| --- | --- | ---: | --- |
| `diffusion_models/` | `10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors` | 22.89 GB | `TenStrip/10Eros-Max` |
| `diffusion_models/` | `10Eros_Max_raw_v1.0_ref2va_int8.safetensors` | 20.20 GB | `TenStrip/10Eros-Max` |
| `text_encoders/` | `qwen3vl_32b_h3_ultra_uncensored_heretic_int8_convrot.safetensors` | 26.36 GB | `ethanfel/Qwen3-VL-32B-Ultra-Heretic-H3-ComfyUI-INT8-ConvRot` |
| `vae/` | `minimax_h3_video_vae_fp16.safetensors` | 5.21 GB | `Comfy-Org/MiniMax-H3` |
| `vae/` | `minimax_h3_audio_vae_fp32.safetensors` | 0.61 GB | `Comfy-Org/MiniMax-H3` |
| `latent_upscale_models/` | `minimax_h3_latent_upscaler_3d_v1_bf16.safetensors` | 0.69 GB | `Comfy-Org/MiniMax-H3` |

### Auto-Masking (On-Demand beim ersten Auto-Maske-Lauf)
Werden erst beim ersten Aufruf von **Auto-Maske per Prompt** in `/workspace/ComfyUI/models/` geladen:
- `LLM/microsoft/Florence-2-large` (`DownloadAndLoadFlorence2Model`)
- `sam2/sam2.1_hiera_base_plus.safetensors` (`DownloadAndLoadSAM2Model`)

### Startbild-Face-Fix ONNX (~1.08 GB, zensurfrei)
| Ordner | Datei | Größe | Quelle (Hugging Face) |
| --- | --- | ---: | --- |
| `face_fix/` | `det_10g.onnx` | 16.9 MB | `Aitrepreneur/insightface` |
| `face_fix/` | `w600k_r50.onnx` | 174.4 MB | `Aitrepreneur/insightface` |
| `face_fix/` | `inswapper_128.onnx` | 554.3 MB | `Aitrepreneur/insightface` |
| `face_fix/` | `GFPGANv1.4.onnx` | 340.3 MB | `Neus/GFPGANv1.4` |

---

## 4. Workflows, Presets & Settings

### VRAM-Management (24-GB- & 32-GB-sicher)
- Bei jedem Wechsel zwischen **Qwen-Image-2.1** und **MiniMax H3 · 10Eros-Max** sowie zwischen **BF16** und **INT8** ruft `webui/app.py` automatisch `POST http://127.0.0.1:8188/free` mit `{"unload_models": true, "free_memory": true}` auf.
- Qwen-LoRAs laufen mit `strength_clip = 0.0`, damit der 9-GB-Qwen3-VL-Encoder nicht im RAM/VRAM dupliziert wird.

### Qwen-Image-2.1 (`workflows/qwen_21_edit_api.json`)
- **Node-Kette:** `UNETLoader` (`weight_dtype: "default"`) → `LoraLoader` (dynamisch verkettet) → `QwenImage21Cache` (`device: "auto"`) → `CFGNorm` (`strength: 1.0`, nur aktiv bei `CFG > 1.0`) → `KSampler` → `VAEDecode` → `SaveImage`.
- **Conditioning:** `CLIPLoader` (`type: "qwen_image"`) + `VAELoader` + `LoadImage` → `TextEncodeQwenImage21` (Autogrow-Inputs `images.image_1`, optional `images.image_2` für Multi-Referenz-Edits; Output `[2]` liefert das exakte 64-Kanal-Latent passend zum Seitenverhältnis von `<image1>`).
- **`Denoising Strength` (`0.10–1.00`, Standard `1.00`):**
  - Bei **`1.00`** (oder im reinen Text-to-Image-Modus ohne `<image1>`) nutzt der Graph den nativen Qwen-Edit-Pfad mit leerem Latent `[TextEncodeQwenImage21, 2]`.
  - Bei **`< 0.99`** und vorhandenem `<image1>` (Einzelbild oder Bulk) schaltet `webui/app.py` automatisch auf den **Img2Img-Latent-Pfad** um (`ImageScale` auf `32er`-Vielfache → `VAEEncode` → `KSampler` mit identischer `resolution = 0` im `TextEncodeQwenImage21`): **`0.35–0.65`** erhält Falten, Konturen und Pose stark; **`0.70–0.90`** erlaubt stärkere Stoff-/Bildänderungen bei erhaltener Grundstruktur. Der Slider liegt direkt unter den 7 Presets in Abschnitt `⑤ Preset & Geschwindigkeit`, sodass die gewählte `Denoising Strength` beim Preset-Wechsel erhalten bleibt.
- **Empfohlene Presets in der Web-UI:**
  - **Max-Qualität:** `qwen_image_2.1_bf16`, `chatrlabs-omni-lora` (`0.80`), `26 Steps`, `CFG 3.5`, `CFGNorm 1.0`, `res_multistep` / `simple`, Auflösung `1280`, `KV-Cache = default`, `Anzahl Generierungen = 2`, **Fotorealismus-Boost aus**, sowie vorbelegter `<image1>`-Prompt.
  - **Turbo Realismus (~6× schneller):** `qwen_image_2.1_bf16` (oder `int8_convrot`), `chatrlabs-omni-lora` (`1.0`) + `chatrlabs-omni-turbo-8step` (`1.0`), `8 Steps`, `CFG 1.0` (`CFGNorm` automatisch aus), `euler` / `simple`, Auflösung `0`, **Fotorealismus-Boost an**.
  - **`turbonu` (1-Klick-Preset + Auto-Prompt):** `qwen_image_2.1_bf16`, `chatrlabs-omni-lora` (`1.0`) + `chatrlabs-omni-turbo-8step` (`1.0`), `8 Steps`, `CFG 1.0`, `euler` / `simple`, Auflösung `0`, `KV-Cache = default`, `Anzahl Generierungen = 5`, **Fotorealismus-Boost an** (`QWEN_REALISM_POS_SUFFIX` + `QWEN_REALISM_NEG_DEFAULT`) sowie vorbelegter `<image1>`-Prompt.
  - **`nacktscanner` (1-Klick-Preset + Auto-Prompt):** `qwen_image_2.1_bf16`, `chatrlabs-omni-lora` (`1.0`) + `chatrlabs-omni-turbo-8step` (`1.0`), `8 Steps`, `CFG 1.0`, `euler` / `simple`, Auflösung `1280`, `KV-Cache = default`, `Anzahl Generierungen = 2`, **Fotorealismus-Boost an** (`QWEN_REALISM_POS_SUFFIX` + `QWEN_REALISM_NEG_DEFAULT`) sowie vorbelegter Semi-Sheer-/BH-Konturen-Prompt (`image 1`).
  - **`nacktscanner quality` (1-Klick-Preset + Auto-Prompt):** `qwen_image_2.1_bf16`, `chatrlabs-omni-lora` (`1.0`, ohne Turbo-LoRA), `26 Steps`, `CFG 5.0`, `CFGNorm 1.0`, `res_multistep` / `simple`, Auflösung `1280`, `KV-Cache = default`, `Anzahl Generierungen = 2`, **Fotorealismus-Boost aus** (Negativ-Prompt `QWEN_REALISM_NEG_DEFAULT` aktiv) sowie vorbelegter Semi-Sheer-/BH-Konturen-Prompt (`image 1`).
  - **`Quality Breast more real sag` (1-Klick-Preset + Auto-Prompt):** `qwen_image_2.1_bf16`, `chatrlabs-omni-lora` (`1.0`, ohne Turbo-LoRA), `26 Steps`, `CFG 3.5`, `CFGNorm 1.0`, `res_multistep` / `simple`, Auflösung `1280`, `KV-Cache = default`, `Anzahl Generierungen = 2`, **Fotorealismus-Boost aus** (Negativ-Prompt `QWEN_REALISM_NEG_DEFAULT` aktiv) sowie vorbelegter Breast-Reshape-Prompt (`image 1`).
  - **`transbikini` (1-Klick-Preset + Auto-Prompt):** `qwen_image_2.1_bf16`, `chatrlabs-omni-lora` (`1.0`) + `chatrlabs-omni-turbo-8step` (`1.0`), `8 Steps`, `CFG 1.0`, `euler` / `simple`, Auflösung `1280`, `KV-Cache = default`, `Anzahl Generierungen = 2`, **Fotorealismus-Boost an** (`QWEN_REALISM_POS_SUFFIX` + `QWEN_REALISM_NEG_DEFAULT`) sowie vorbelegter Translucent-Bikini-Prompt (`image 1`).
- **Bulk-Modus (Stapelverarbeitung):** Im Bereich **Bulk-Modus: Mehrere Bilder gleichzeitig verarbeiten** (`gr.File` mit Mehrfachauswahl) lassen sich mehrere Eingabebilder auf einmal hochladen. Die Web-UI arbeitet jedes Bild nacheinander mit `Anzahl Generierungen` Varianten VRAM-sicher ab, streamt alle Ergebnisse live in die Galerie und stellt ab `> 1` generiertem Bild automatisch ein **ZIP-Archiv (`Bulk-Download`)** bereit.
- **Schalter `Turbo-Modus (8 Steps)`:** Aktiviert per Checkbox `chatrlabs-omni-turbo-8step-fp32 @ 1.0`, `8 Steps`, `CFG 1.0` und `euler / simple`, ohne Prompt, `Denoising Strength` oder `LoRA 1` zu verändern.
- **Fotorealismus-Boost:** Ergänzt automatisch natürliche Hautporen-/Filmgrain-Cues im Prompt und hinterlegt den Anti-Plastik-Negativ-Prompt (`plastic skin, waxy skin, airbrushed, ...`).

### Integriertes Inpainting in `Qwen-Image-2.1 (Bild-Edit / T2I)`
Innerhalb des Hauptmodells `Qwen-Image-2.1 (Bild-Edit / T2I)` stehen drei umschaltbare Modi bereit (`Modus (Edit / Inpainting)`), die alle Presets (`Turbo`, `turbonu`, `Max-Qualität`, `nacktscanner`, `nacktscanner quality`, `Quality Breast more real sag`, `transbikini`), den Schalter `Turbo-Modus (8 Steps)`, `Denoising Strength` sowie optional `<image2>` direkt unterstützen:
- **`Standard (Vollbild-Edit / T2I)`:** Klassischer Vollbild-Edit, Multi-Referenz-Edit (`<image2>`), Bulk-Stapelverarbeitung oder Text-to-Image.
- **`Inpainting per Prompt (Auto-Maske: Florence-2 + SAM2)`:** Regulärer Bild-Upload (einzeln oder im Bulk-Modus) + englischer Masken-Prompt (`clothing`, `shirt`, `dress`, `pants`) + optionaler Objekt-Index + Button **`Nur Maske testen (Vorschau)`**. Die Maske wird per `GrowMask` + `ImageBlur` weichgezeichnet und per `ImageCompositeMasked` auf das unberührte Originalfoto zurückgestitcht (`qwen21_inpaint`).
- **`Manuelles Inpainting (Pinsel / Masken-Upload)`:** Das oben hochgeladene `<image1>` wird automatisch verkleinert (max. 1024 px) als Data-URL in einen eigenen leichten Canvas-Masken-Editor geladen (kein Upload während des Malens; verhindert Gradio-ImageEditor-Upload-Stürme und `ClientDisconnect`-Hänger). Per Mausrad oder **+ / −** (`100%` setzt zurück) lässt sich bis `1200 %` ins Bild hineinzoomen und per **✋ Verschieben**, Rechts-/Mittelklick-Ziehen oder `Leertaste`+Ziehen der Ausschnitt verschieben; über **⛶ Vollbildmodus** (Beenden via Button oder `Esc`) vergrößert sich der Editor auf die volle Fensterfläche, wobei Pinselstriche erhalten bleiben. Erst beim Generieren wird die Maske einmalig übertragen, die Pipeline nutzt automatisch das unberührte Original in voller Auflösung und skaliert die Pinselmaske passgenau darauf. Alternativ ist ein Upload für eine fertige binäre Maske vorhanden. Bereiche außerhalb der Maske bleiben zu 100 % unverändert.
- **Masken-Regler:** **`Mask Blur (px)`** (`0–32`, Standard `16`) für weiche Übergänge und **`Mask Grow (px)`** (`0–24`, Standard `8`) zur Maskenerweiterung vor dem Feathering.
- **Tab `Hilfe & Anleitung`:** Integrierte Übersicht zu Schnellstart, den drei Modi, jedem einzelnen Knopf und den wichtigsten Reglern.

- **UI & Monitoring:** Direkte PNG-Einzelbildansicht (**Aktuelles Ergebnis**) über der Galerie sowie Live-Fortschrittsbalken inkl. ETA über ComfyUI-WebSocket (`/ws`) für alle Modi. Alle **Sofort abbrechen**-Buttons (Qwen-Image-2.1, MiniMax H3) sowie der globale Button **`Sofort stoppen (ComfyUI)`** in der Kopfleiste unterbrechen laufende ComfyUI-Generierungen direkt im aktuellen Step via `POST /interrupt` + `POST /queue {"clear": true}` (bereits fertige Bilder einer Serie bleiben erhalten).
- **Tab `Output-Viewer (Live)` (Port `7860`, kein extra Port nötig):** Zeigt live alle Bilder und Videos aus `/workspace/output` (neueste zuerst, automatischer flackerfreier 5-Sekunden-Refresh via `queue=False`). Funktioniert auch **während** laufender Generierungen im selben oder einem zweiten Browser-Tab auf Port `7860` — inkl. Dateinamen-/Ordner-Filter, Anzeige-Limit (`24/50/100/200/Alle`), Klick-Großansicht mit Auflösung/Dateigröße/Zeitstempel, MP4/WebM-Video-Vorschau und ZIP-Download der angezeigten Bilder (`allowed_paths=[str(OUTPUT_DIR)]`).

### Praxis-Tipps: Geschwindigkeit & Körperproportionen
- **Schneller generieren:**
  - Unter **Erweitert → Ziel-Auflösung (Pixelbudget)** bei hochauflösenden Fotos (`> 1500 px`) **`1024`** oder **`1280`** statt `0` wählen (ca. **2×–3× schneller**).
  - Für schnelle Entwürfe **Preset: Turbo** (`8 Steps`, `CFG 1.0`, `chatrlabs-omni-turbo-8step` @ `1.0`, `euler`/`simple`) nutzen; im Qualitätsmodus reichen meist **`20–24 Steps`** statt `35`.
  - Alternativ `qwen_image_2.1_int8_convrot` wählen oder beim Deploy eine schnellere GPU (`NVIDIA L40`, `L40S`, `RTX 6000 Ada` oder `RTX 5090`) einsetzen.
- **Zu große Körperteile verhindern:**
  - **Omni-LoRA `Stärke 1`** von `0.80` auf **`0.45–0.65`** absenken (größter Hebel gegen LoRA-Bias).
  - Im Modus **Max-Qualität** (`CFG 2.5–3.5`, `CFGNorm 1.0`) arbeiten, damit der Negativ-Prompt aktiv bleibt (`exaggerated proportions, oversized anatomy, enlarged breasts, altered body shape, ...`).
  - Im Änderungs-Prompt explizit auf `<image1>` verankern (`keeping the exact same slim body silhouette, exact original natural body proportions, do not enlarge any body parts`) oder den integrierten Inpainting-Modus (`Inpainting per Prompt` oder `Manuelles Inpainting`) nutzen, um den Bereich außerhalb der Maske unverändert zu halten.

### MiniMax H3 · 10Eros-Max v1.0 (dynamischer Graph gegen `/object_info`)
- **Node-Kette:** `UNETLoader` → `MiniMaxH3SigmaShift (12/3)` → `CLIPLoader (type: "minimax")` + `VAELoader` (Video & optional Audio) + `LoadImage` (Startbild, optional Gesichts-Referenz & Endbild) → `MiniMaxH3ImageToVideo` (I2V) **oder** `MiniMaxH3ReferenceToVideo` (`ref_image_size: "max"`, `<Picture 1>`/`<Picture 2>`) + `MiniMaxH3AddGuide` (Frame-0/-1-Anker) → `BasicGuider` (`CFG = 1.0`, oder `CFGGuider` + `CLIPTextEncode` bei `CFG > 1.0`) → `SamplerCustomAdvanced` (Pass 1) → *(bei aktivem 2-Pass)* `LatentUpscaleModelLoader` + `MiniMaxH3LatentUpscaleWithModel` → High-Res Conditioning/Anker → `SamplerCustomAdvanced` (Pass 2, `shift=12`-kompensiertes Denoise) → `VAEDecode` (Pass 2) + optional `VAEDecodeAudio` (immer Pass 1) → `CreateVideo (24 FPS)` → `SaveVideo` (`format: "mp4"`, `format.codec: "h264"`).
- **Modi in der Web-UI:**
  - **⚡ Turbo (Standard):** `10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ` (Hybrid/FL2VA), `8 Steps` (Pass 2: `4`), `euler / simple`, `CFG 1.0`.
  - **🎬 Qualität (ohne Turbo):** `10Eros_Max_raw_v1.0_ref2va_int8`, `20 Steps` (Pass 2: `6`), `res_multistep / simple`, `CFG 1.0`. Im `Auto`-Conditioning-Modus läuft dieses Modell nativ über `MiniMaxH3ReferenceToVideo` + `MiniMaxH3AddGuide`.
- **2-Pass 3D-Latent-Upscaler (Standard an):** Skaliert den 24-Kanal-Video-Latent per `minimax_h3_latent_upscaler_3d_v1_bf16.safetensors` direkt im Latent-Raum (`480p → 720p` bzw. `640p → 1080p`) und verfeinert mit invertiertem `shift_video=12.0`-Start-Sigma (`0.30`). Stereo-Audio wird direkt aus Pass 1 dekodiert.
- **👤 Startbild-Face-Fix (`webui/face_fix.py`, Standard an):** Reines ONNX-Post-Processing (`SCRFD` + `ArcFace` + `inswapper_128` + `GFPGANv1.4`, PyAV mit verlustfreiem Audio-Erhalt, ohne NSFW-Filter) verankert Startbild-Gesichter per 1-zu-1-Tracking und optionalem `<Picture 2>`-Close-up im Video zurück auf das Original — fremde neu ins Bild tretende Personen bleiben unberührt. Zusätzlich über den Knopf **„👤 Face-Fix jetzt auf aktuelles Video anwenden“** auf bereits fertige Videos anwendbar.
- **Audio-Ausschalter (`🔊 Nativen H3-Ton (Audio) generieren`):** Standardmäßig aktiv; deaktiviert wird ein stummes MP4 ohne Tonspur erzeugt (Audio-VAE und `VAEDecodeAudio` werden übersprungen).
- **✨ Prompt verbessern (KI):** Analysiert Startbild (und optional Endbild) + Stichwort-Prompt lokal mit `huihui-ai/Huihui-Qwen3-VL-4B-Instruct-abliterated` (On-Demand-Download ~8.9 GB beim ersten Klick, anschließend vollständiges VRAM-Cleanup) und erzeugt einen englischen MiniMax-H3-Video- und Audio-Prompt.
- **Auflösung & Dauer:** `480p`, `720p` *(Standard)* oder `1080p (2-Pass HD)` mit wählbarem Seitenverhältnis (`Auto`, `16:9`, `9:16`, `1:1`, auf Vielfache von `32` gerundet); Dauer `2.0–15.0 s` wird automatisch auf das H3-Blockraster (`17k + 5` Frames bei `24 FPS`, z. B. `5 s → 124 Frames`) aufgerundet.
- **Qwen → MiniMax H3 Übergabe:** Button **`Letztes Qwen-Bild → MiniMax H3 übernehmen`** lädt das letzte Qwen-Ergebnis direkt als Startbild, leert VRAM per `/free` und wechselt in den Video-Modus.

---

## 5. Änderungen, neue LoRAs & Deployment

### Neue LoRAs hinzufügen
1. `.safetensors`-Datei per JupyterLab (Port `8888`) oder `curl -fL` (`.part` + `mv`) in `/workspace/ComfyUI/models/loras/` ablegen.
2. In der Web-UI auf **LoRAs aktualisieren** klicken — kein Neustart nötig.

### Code oder Workflows ändern & dauerhaft deployen
1. Lokal in `webui/app.py`, `workflows/*.json` oder `docker/*` anpassen und Syntax prüfen:
   ```powershell
   python -m py_compile webui/app.py docker/download_models.py
   ```
2. **Schnelltest auf laufendem Pod:** Per `scp` nach `/opt/app/...` kopieren und die Gradio Web-UI neu starten (`kill "$(cat /workspace/logs/webui.pid)" && rm -f /workspace/logs/webui.pid && /opt/app/boot.sh`).
3. **Dauerhaft ins Image übernehmen:**
   ```powershell
   git add -A
   git commit -m "Update WebUI / workflows"
   git push origin main
   ```
   GitHub Actions baut automatisch das aktualisierte `ghcr.io/richmann03/runpod-qwen-wan22:v2`.

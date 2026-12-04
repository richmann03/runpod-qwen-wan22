# Runpod Qwen-Image-2.1 & Wan 2.2 I2V 14B Studio

Persistentes Image- & Auto-Download-Setup (ohne Network Volume) für Runpod mit ComfyUI + Gradio-Web-UI für:
1. **Qwen-Image-2.1** (fotorealistisches Bild-Editing, Kontur-/Falten-Inpaint, Multi-Referenz-Editing und Text-to-Image, BF16 & INT8, inkl. Uncensored Omni LoRA & 8-Step Turbo LoRA)
2. **Wan 2.2 I2V 14B FP8** (Image-to-Video mit 4-Step Lightning-Modus oder 20-Step Qualitätsmodus, direkter 1-Klick-Übergabe aus Qwen-Image-2.1, 5 kuratierten Anatomie-/Physik-/Realismus-LoRAs und H.264-MP4-Ausgabe)

---

## 1. Runpod-Infrastruktur (ohne Network Volume)

| Ressource | Name | ID | Konfiguration | Kosten |
| --- | --- | --- | --- | --- |
| **Custom Template** | `qwen-wan22-auto` | `7p1u24a455` | Image `ghcr.io/richmann03/runpod-qwen-wan22:v1`, Container-Disk `120 GB`, Mounts `{}`, CUDA `12.8–13.2`, Ports `7860/http`, `8188/http`, `8888/http`, `22/tcp`, `startJupyter: true`, `startSsh: true`, Env `CIVITAI_API_KEY={{ RUNPOD_SECRET_CIVITAI_API_KEY }}`, `HF_TOKEN={{ RUNPOD_SECRET_HF_TOKEN }}` | `$0.00` *(Disk beim laufenden Pod `~$0.017/hr`)* |
| **Account Secrets** | `CIVITAI_API_KEY`, `HF_TOKEN` | `00d0rqg54r`, `i7feupoosi` | Verschlüsselte Runpod-Secrets für automatische Downloads | `$0.00` |
| **Network Volumes** | — | — | Keine benötigt (`$0.00/Monat` Fixkosten) | `$0.00/Mo` |

### Pod selbstständig im Browser starten (`https://console.runpod.io`)
1. **Pods → Deploy** öffnen (`Network Volume` leer lassen).
2. Oben auf **Change Template → My templates → `qwen-wan22-auto` (`7p1u24a455`)** umstellen.
3. **Beliebige GPU ≥ 32 GB VRAM** in einem beliebigen Data Center wählen. `Total disk: 120 GB` ist bereits vorkonfiguriert.
   - **Günstig (Basis):** `NVIDIA A40` (`48 GB`, ~$0.59/hr Secure / ~$0.35/hr Community).
   - **Deutlich schneller:** `NVIDIA L40` (`48 GB`, ~$0.82/hr Secure), `NVIDIA L40S` / `RTX 6000 Ada` (`48 GB`, ~$1.09/hr Secure) oder **`RTX 5090`** (`32 GB`, ~$1.39/hr Secure / ~$0.69/hr Community, bestes Tempo/€).
4. **Deploy Pod** klicken.
5. **Gesamtstartzeit ca. 4–8 Minuten** (1–3 Min. Image-Pull & Container-Boot, 3–5 Min. automatischer Modell-Download nach `/workspace/ComfyUI/models/`, 20–30 Sek. Start von ComfyUI `8188` + Gradio `7860`). Beim allerersten Einsatz der Auto-Maske auf einem frischen Pod werden Florence-2 und SAM2 einmalig nachgeladen (+20–40 Sek.).
6. Im Pod auf **Connect** klicken:
   - **Port `7860` (HTTP):** Gradio Studio Web-UI *(während des Modell-Downloads zunächst `502`, nach Abschluss einfach `F5` drücken)*
   - **Port `8188` (HTTP):** ComfyUI direkt
   - **Port `8888` (HTTP):** JupyterLab (z. B. zum Herunterladen aus `/workspace/output` oder Hochladen eigener LoRAs)
7. **Terminate statt Stop:** Da bewusst kein Network Volume (`mounts: {}`) verwendet wird, setzt **Stop** die `120 GB` Container-Disk ohnehin zurück und bindet den Pod fest an eine einzelne Host-GPU. Nach der Nutzung gewünschte Outputs herunterladen und den Pod über **Pods → Terminate** beenden → laufende Kosten stoppen sofort auf **`$0.00/hr`** und **`$0.00/Monat`**.

---

## 2. Projekt- & Container-Struktur

| Lokal (`runpod-flux-inpaint/`) | Im Container (`/opt/` & `/workspace/`) | Zweck |
| --- | --- | --- |
| `Dockerfile` / `.dockerignore` | `/opt/uv`, `/opt/python`, `/opt/venv`, `/opt/ComfyUI` | Python `3.11`, `torch 2.11+cu128`, ComfyUI, `ComfyUI-Manager`, `rgthree-comfy`, `ComfyUI-Florence2`, `ComfyUI-segment-anything-2` |
| `.github/workflows/build-image.yml` | — | Baut automatisch `ghcr.io/richmann03/runpod-qwen-wan22:v1` (`linux/amd64`) bei Push auf `main` |
| `docker/entrypoint.sh` & `docker/boot.sh` | `/opt/app/entrypoint.sh`, `/opt/app/boot.sh` | Startet SSH/Jupyter (`/start.sh`), legt `/workspace/ComfyUI/models/{...,LLM,sam2}` an, verlinkt `/opt/ComfyUI/{models,output,input}` → `/workspace/`, startet Auto-Download, ComfyUI (`8188`) & Gradio (`7860`) |
| `docker/download_models.py` | `/opt/app/download_models.py` | Atomarer Download der HF-Modelle & 5 Civitai-LoRAs (abschaltbar per `DOWNLOAD_QWEN=0` / `DOWNLOAD_WAN22=0` / `DOWNLOAD_CIVITAI_LORAS=0`) |
| `webui/app.py` | `/opt/app/webui/app.py` | Gradio Web-UI (Port `7860`): zwei Tabs (**Studio** + **Output-Viewer (Live)** für `/workspace/output` alle 5 s ohne Queue-Blockade), Modell-Umschalter, globaler & modellspezifischer Sofort-Abbruch (`POST /interrupt` + `POST /queue {"clear": true}`), VRAM-`/free`, `Denoising Strength`-Regler (Edit/Img2Img), Presets `turbonu`, `nacktscanner` & `nacktscanner quality` & Bulk-Stapelverarbeitung (inkl. ZIP-Download), Florence-2/SAM2-Auto-Maske & Pinsel-Editor, 8 Kontur-Inpaint-Presets, Live-Fortschrittsbalken + ETA (`/ws`), direkte PNG-Ergebnisansicht, Qwen→Wan-Übergabe |
| `workflows/qwen_21_edit_api.json` | `/opt/app/workflows/qwen_21_edit_api.json` | ComfyUI-API-Workflow für Qwen-Image-2.1 |
| `workflows/qwen_21_contour_inpaint_api.json` | `/opt/app/workflows/qwen_21_contour_inpaint_api.json` | ComfyUI-API-Workflow für Qwen-Image-2.1 Kontur- & Falten-Inpaint |
| `workflows/wan22_i2v_api.json` | `/opt/app/workflows/wan22_i2v_api.json` | ComfyUI-API-Workflow für Wan 2.2 I2V 14B |
| `docs/wan22_loras_installed.md` | — | Übersicht & Stärke-Budgets der 5 kuratierten Wan-2.2-LoRAs |
| `docs/qwen21_nodes_filtered.json` | — | Gefilterte `/object_info`-Node-Schemas (Qwen) |
| — | `/workspace/logs/` | `start.log`, `download.log`, `comfyui.log`, `webui.log`, `*.pid` |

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

### 5 kuratierte Wan-2.2-Civitai-LoRAs (`loras/wan22/{high,low}/`)
Werden über `CIVITAI_API_KEY` automatisch nach `/workspace/ComfyUI/models/loras/wan22/` geladen: `DR34ML4Y_I2V_14B_HIGH_V2`, `BounceHighWan2_2`, `DR34ML4Y_I2V_14B_LOW_V2`, `Wan2.2-I2V-Low-MysticXXX` und `W25_Realistic_I2V_LOW_v2` (Details & Stärke-Budgets in [`docs/wan22_loras_installed.md`](docs/wan22_loras_installed.md)).

### Auto-Masking (On-Demand beim ersten Auto-Maske-Lauf)
Werden erst beim ersten Aufruf von **Auto-Maske per Prompt** in `/workspace/ComfyUI/models/` geladen:
- `LLM/microsoft/Florence-2-large` (`DownloadAndLoadFlorence2Model`)
- `sam2/sam2.1_hiera_base_plus.safetensors` (`DownloadAndLoadSAM2Model`)

---

## 4. Workflows, Presets & Settings

### VRAM-Management (24-GB- & 32-GB-sicher)
- Bei jedem Wechsel zwischen **Qwen-Image-2.1** und **Wan 2.2 I2V** sowie zwischen **BF16** und **INT8** ruft `webui/app.py` automatisch `POST http://127.0.0.1:8188/free` mit `{"unload_models": true, "free_memory": true}` auf.
- Qwen-LoRAs laufen mit `strength_clip = 0.0`, damit der 9-GB-Qwen3-VL-Encoder nicht im RAM/VRAM dupliziert wird.

### Qwen-Image-2.1 (`workflows/qwen_21_edit_api.json`)
- **Node-Kette:** `UNETLoader` (`weight_dtype: "default"`) → `LoraLoader` (dynamisch verkettet) → `QwenImage21Cache` (`device: "auto"`) → `CFGNorm` (`strength: 1.0`, nur aktiv bei `CFG > 1.0`) → `KSampler` → `VAEDecode` → `SaveImage`.
- **Conditioning:** `CLIPLoader` (`type: "qwen_image"`) + `VAELoader` + `LoadImage` → `TextEncodeQwenImage21` (Autogrow-Inputs `images.image_1`, optional `images.image_2` für Multi-Referenz-Edits; Output `[2]` liefert das exakte 64-Kanal-Latent passend zum Seitenverhältnis von `<image1>`).
- **`Denoising Strength` (`0.10–1.00`, Standard `1.00`):**
  - Bei **`1.00`** (oder im reinen Text-to-Image-Modus ohne `<image1>`) nutzt der Graph den nativen Qwen-Edit-Pfad mit leerem Latent `[TextEncodeQwenImage21, 2]`.
  - Bei **`< 0.99`** und vorhandenem `<image1>` (Einzelbild oder Bulk) schaltet `webui/app.py` automatisch auf den **Img2Img-Latent-Pfad** um (`ImageScale` auf `32er`-Vielfache → `VAEEncode` → `KSampler` mit identischer `resolution = 0` im `TextEncodeQwenImage21`): **`0.35–0.65`** erhält Falten, Konturen und Pose stark; **`0.70–0.90`** erlaubt stärkere Stoff-/Bildänderungen bei erhaltener Grundstruktur. Alle 5 Bild-Edit-Presets (`Turbo`, `turbonu`, `nacktscanner`, `nacktscanner quality`, `Max-Qualität`) setzen `Denoising Strength` automatisch auf `1.00` zurück.
- **Empfohlene Presets in der Web-UI:**
  - **Max-Qualität:** `qwen_image_2.1_bf16`, `chatrlabs-omni-lora` (`0.80`), `26 Steps`, `CFG 3.5`, `CFGNorm 1.0`, `res_multistep` / `simple`, Auflösung `1280`, `KV-Cache = default`, `Anzahl Generierungen = 2`, **Fotorealismus-Boost aus**, sowie vorbelegter `<image1>`-Prompt.
  - **Turbo Realismus (~6× schneller):** `qwen_image_2.1_bf16` (oder `int8_convrot`), `chatrlabs-omni-lora` (`1.0`) + `chatrlabs-omni-turbo-8step` (`1.0`), `8 Steps`, `CFG 1.0` (`CFGNorm` automatisch aus), `euler` / `simple`, Auflösung `0`, **Fotorealismus-Boost an**.
  - **`turbonu` (1-Klick-Preset + Auto-Prompt):** `qwen_image_2.1_bf16`, `chatrlabs-omni-lora` (`1.0`) + `chatrlabs-omni-turbo-8step` (`1.0`), `8 Steps`, `CFG 1.0`, `euler` / `simple`, Auflösung `0`, `KV-Cache = default`, `Anzahl Generierungen = 5`, **Fotorealismus-Boost an** (`QWEN_REALISM_POS_SUFFIX` + `QWEN_REALISM_NEG_DEFAULT`) sowie vorbelegter `<image1>`-Prompt.
  - **`nacktscanner` (1-Klick-Preset + Auto-Prompt):** `qwen_image_2.1_bf16`, `chatrlabs-omni-lora` (`1.0`) + `chatrlabs-omni-turbo-8step` (`1.0`), `8 Steps`, `CFG 1.0`, `euler` / `simple`, Auflösung `1280`, `Denoising Strength = 1.00`, `KV-Cache = default`, `Anzahl Generierungen = 2`, **Fotorealismus-Boost an** (`QWEN_REALISM_POS_SUFFIX` + `QWEN_REALISM_NEG_DEFAULT`) sowie vorbelegter Semi-Sheer-/BH-Konturen-Prompt (`image 1`).
  - **`nacktscanner quality` (1-Klick-Preset + Auto-Prompt):** `qwen_image_2.1_bf16`, `chatrlabs-omni-lora` (`1.0`, ohne Turbo-LoRA), `26 Steps`, `CFG 5.0`, `CFGNorm 1.0`, `res_multistep` / `simple`, Auflösung `1280`, `Denoising Strength = 1.00`, `KV-Cache = default`, `Anzahl Generierungen = 2`, **Fotorealismus-Boost aus** (Negativ-Prompt `QWEN_REALISM_NEG_DEFAULT` aktiv) sowie vorbelegter Semi-Sheer-/BH-Konturen-Prompt (`image 1`).
- **Bulk-Modus (Stapelverarbeitung):** Im Bereich **Bulk-Modus: Mehrere Bilder gleichzeitig verarbeiten** (`gr.File` mit Mehrfachauswahl) lassen sich mehrere Eingabebilder auf einmal hochladen. Die Web-UI arbeitet jedes Bild nacheinander mit `Anzahl Generierungen` Varianten VRAM-sicher ab, streamt alle Ergebnisse live in die Galerie und stellt ab `> 1` generiertem Bild automatisch ein **ZIP-Archiv (`Bulk-Download`)** bereit.
- **Schalter `Turbo-Modus (8 Steps)`:** Aktiviert per Checkbox `chatrlabs-omni-turbo-8step-fp32 @ 1.0`, `8 Steps`, `CFG 1.0` und `euler / simple`, ohne Prompt, `Denoising Strength` oder `LoRA 1` zu verändern.
- **Fotorealismus-Boost:** Ergänzt automatisch natürliche Hautporen-/Filmgrain-Cues im Prompt und hinterlegt den Anti-Plastik-Negativ-Prompt (`plastic skin, waxy skin, airbrushed, ...`).

### Qwen-Image-2.1 Kontur- & Falten-Inpaint (`workflows/qwen_21_contour_inpaint_api.json`)
- **Schalter `Turbo-Modus (8 Steps, ~6–8× schneller)`:** Setzt direkt neben dem Preset-Dropdown `chatrlabs-omni-turbo-8step-fp32 @ 1.0`, `8 Steps`, `CFG 1.0`, `euler / simple` sowie `Arbeitsauflösung 1280` (ca. 6–8× schneller als 35 Steps in voller Originalauflösung). Prompt, Maske, `Denoising Strength`, `Haut-Korn (Grain)` und `LoRA 1` (Omni-LoRA) bleiben unberührt — auch wenn danach ein anderes Kontur-Inpaint-Preset gewählt wird.
- **Zwei Masken-Modi (parallel umschaltbar):**
  - **Auto-Maske per Prompt (Florence-2 + SAM2, Standard):** Regulärer Bild-Upload + englischer Masken-Prompt (`shirt`, `t-shirt`, `top`, `clothing`, `dress`, `jeans`) + optionaler Objekt-Index + Button **`Nur Maske testen (Vorschau)`**. Der `gr.ImageEditor` bleibt im Auto-Modus ausgeblendet (Gradio-6-Upload-Loop-Workaround).
  - **Manuell per Pinsel / Masken-Upload:** Aktiviert `gr.ImageEditor` zum direkten Übermalen auf `image 1` sowie optionalen Upload einer binären Maske.
- **8 Kontur-Inpaint-Presets (`gr.Dropdown` mit `.change()`-Event):**
  Alle Felder bleiben nach Preset-Auswahl frei editierbar. Die 5 Körper-Presets (`1.`–`5.`) arbeiten ohne 2. Referenzbild über explizite `<image1>`-Referenzierung (Hautton-, Poren-, Licht- und Grain-Abgleich zur sichtbaren Haut von `<image1>`), setzen `Denoise = 1.00` (nutzt das native leere Edit-Latent `[TextEncodeQwenImage21, 2]` statt `VAEEncode`) und befüllen den `Masken-Prompt` für Auto-Maske gleich passend mit. Die 2 Stoff-Kontur-Presets (`6.` und `7.`) halten `VAEEncode` aktiv (`Denoise 0.74` bzw. `0.70`, engeres `Mask Grow = 4 px` / `Mask Blur = 12 px`) und arbeiten gezielt nur den Stoff, Faltenwurf und Konturen samt realistischer Haut bzw. Unterkleidung darunter heraus (inkl. eigenem Negativ-Prompt). `ColorMatch` ist im Image/Workflow nicht als Node installiert; weiche Übergänge und Textur werden über `GrowMask` + `ImageBlur` + `ImageAddNoise` (`Haut-Korn (Grain)`) vor `ImageCompositeMasked` gesteuert.

| Preset | Denoise | Mask Blur | Mask Grow | Omni-LoRA (`LoRA 1`) | Grain | Masken-Prompt | Haupt-Prompt |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `Kleidung (Falten & Konturen)` | `0.45` | `18 px` | `6 px` | `None (0.00)` | `0.00` | `clothing` | Leer + Kleidungs-Placeholder |
| `1. Oberkörper Front` | `1.00` | `22 px` | `10 px` | `0.90` | `0.03` | `shirt, top, upper body clothing` | Auto-Prompt (`<image1>`, Oberkörper Front) |
| `2. Ganzer Körper Front` | `1.00` | `24 px` | `12 px` | `1.00` | `0.03` | `clothing` | Auto-Prompt (`<image1>`, Ganzer Körper Front) |
| `3. Unterkörper Hinten` | `1.00` | `22 px` | `10 px` | `0.90` | `0.03` | `pants, skirt, shorts, lower body clothing` | Auto-Prompt (`<image1>`, Unterkörper Hinten) |
| `4. Ganzer Körper Hinten` | `1.00` | `24 px` | `12 px` | `1.00` | `0.03` | `clothing` | Auto-Prompt (`<image1>`, Ganzer Körper Hinten) |
| `5. Ganzer Körper (Universal)` | `1.00` | `25 px` | `12 px` | `1.00` | `0.03` | `clothing` | Auto-Prompt (`<image1>`, Universal) |
| `6. Stoff-Konturen & Falten (Haut darunter)` | `0.74` | `12 px` | `4 px` | `0.68` | `0.02` | `clothing` | Auto-Prompt (`<image1>`, feiner transparenter Stoff + Falten + Haut darunter + gezielter Negativ-Prompt) |
| `7. Stoff-Konturen & Falten (Unterkleidung darunter)` | `0.70` | `12 px` | `4 px` | `0.55` | `0.02` | `clothing` | Auto-Prompt (`<image1>`, feiner transparenter Oberstoff + Falten + Unterkleidung darunter + gezielter Negativ-Prompt) |

- **Feinjustierung für Preset `6.` & `7.`:**
  - **`Denoise 0.55–0.65`:** Maximale Stofferhaltung, dezente Konturen und schärfere Faltenbetonung.
  - **`Denoise 0.70–0.74` (Standard):** Ausgewogene Stofftransparenz mit erhaltenen Falten und realistischer Haut bzw. Unterkleidung darunter.
  - **`Denoise 0.80–0.88`:** Stärkere Sichtbarkeit von Haut/Unterkleidung bei weiterhin verankerten Original-Konturen.
  - **Masken-Prompt eingrenzen:** Bei Bedarf auf einzelne Kleidungsstücke wie `shirt, top`, `dress` oder `jeans, pants` setzen und vorab per **`Nur Maske testen (Vorschau)`** prüfen.

- **UI & Monitoring:** Direkte PNG-Einzelbildansicht (**Aktuelles Ergebnis**) über der Galerie sowie Live-Fortschrittsbalken inkl. ETA über ComfyUI-WebSocket (`/ws`) für alle Modi. Alle **Sofort abbrechen**-Buttons (Qwen Edit, Kontur-Inpaint, Wan 2.2 I2V) sowie der globale Button **`Sofort stoppen (ComfyUI)`** in der Kopfleiste unterbrechen laufende ComfyUI-Generierungen direkt im aktuellen Step via `POST /interrupt` + `POST /queue {"clear": true}` (bereits fertige Bilder einer Serie bleiben erhalten).
- **Tab `Output-Viewer (Live)` (Port `7860`, kein extra Port nötig):** Zeigt live alle Bilder und Videos aus `/workspace/output` (neueste zuerst, automatischer flackerfreier 5-Sekunden-Refresh via `queue=False`). Funktioniert auch **während** laufender Generierungen im selben oder einem zweiten Browser-Tab auf Port `7860` — inkl. Dateinamen-/Ordner-Filter, Anzeige-Limit (`24/50/100/200/Alle`), Klick-Großansicht mit Auflösung/Dateigröße/Zeitstempel, MP4/WebM-Video-Vorschau und ZIP-Download der angezeigten Bilder (`allowed_paths=[str(OUTPUT_DIR)]`).

### Praxis-Tipps: Geschwindigkeit & Körperproportionen
- **Schneller generieren:**
  - Unter **Erweitert → Ziel-Auflösung (Pixelbudget)** bei hochauflösenden Fotos (`> 1500 px`) **`1024`** oder **`1280`** statt `0` wählen (ca. **2×–3× schneller**).
  - Für schnelle Entwürfe **Preset: Turbo** (`8 Steps`, `CFG 1.0`, `chatrlabs-omni-turbo-8step` @ `1.0`, `euler`/`simple`) nutzen; im Qualitätsmodus reichen meist **`20–24 Steps`** statt `35`.
  - Alternativ `qwen_image_2.1_int8_convrot` wählen oder beim Deploy eine schnellere GPU (`NVIDIA L40`, `L40S`, `RTX 6000 Ada` oder `RTX 5090`) einsetzen.
- **Zu große Körperteile verhindern:**
  - **Omni-LoRA `Stärke 1`** von `0.80` auf **`0.45–0.65`** absenken (größter Hebel gegen LoRA-Bias).
  - Im Modus **Max-Qualität** (`CFG 2.5–3.5`, `CFGNorm 1.0`) arbeiten, damit der Negativ-Prompt aktiv bleibt (`exaggerated proportions, oversized anatomy, enlarged breasts, altered body shape, ...`).
  - Im Änderungs-Prompt explizit auf `<image1>` verankern (`keeping the exact same slim body silhouette, exact original natural body proportions, do not enlarge any body parts`) oder für feste Außensilhouetten in **Kontur- & Falten-Inpaint** wechseln.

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
   GitHub Actions baut automatisch das aktualisierte `ghcr.io/richmann03/runpod-qwen-wan22:v1`.

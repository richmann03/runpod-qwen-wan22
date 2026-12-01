# Workflow- & Architektur-Notizen: FLUX.1-Fill-dev Inpainting

## 1. Persistente Verzeichnisstruktur auf `/workspace` (Network Volume)
Alle Laufzeitkomponenten, Python, Pakete, Modelle und Logs liegen persistent auf dem Runpod Network Volume unter `/workspace`, sodass jeder neu gestartete Pod mit dem Custom Template sofort einsatzbereit ist:

```text
/workspace/
├── bin/                         # uv Binary
├── python/                      # Standalone Python 3.11 via uv (UV_PYTHON_INSTALL_DIR)
├── venv/                        # Virtuelle Umgebung (PyTorch cu128, ComfyUI, gradio, requests, huggingface_hub)
├── .cache/                      # UV-, Hugging-Face- (HF_HOME), Torch- und Gradio-Caches
├── ComfyUI/
│   ├── custom_nodes/
│   │   ├── ComfyUI-Manager/
│   │   ├── ComfyUI-Florence2/
│   │   ├── ComfyUI-segment-anything-2/
│   │   ├── ComfyUI-Inpaint-CropAndStitch/
│   │   └── rgthree-comfy/
│   └── models/
│       ├── diffusion_models/flux1-fill-dev-fp8.safetensors
│       ├── text_encoders/clip_l.safetensors
│       ├── text_encoders/t5xxl_fp8_e4m3fn.safetensors
│       ├── vae/ae.safetensors
│       └── loras/               # Eigene LoRAs (automatisch im Gradio-Dropdown)
├── webui/app.py                 # Gradio-UI auf 0.0.0.0:7860
├── workflows/flux_fill_anatomy_api.json
├── docs/object_info.json        # Live-Dump von ComfyUI /object_info (gitignored)
├── logs/                        # start.log, bootstrap.log, comfyui.log, webui.log, *.pid
└── start.sh                     # Autostart-Skript (ComfyUI :8188 -> Gradio :7860)
```

- **Kein Depth-ControlNet**, **keine Safety-Checker / NSFW-Blocker / Moderations-Filter**.
- **Downloads** erfolgen in `bootstrap_volume.sh` ausschließlich nach Existenzprüfung von `/workspace` über `hf download` bzw. `curl -fL` in `.part`-Dateien mit anschließendem atomarem `mv`.

## 2. Boot-Sequenz & Standalone-Betrieb im Browser
Das Runpod Custom Template (`flux-anatomy-inpaint`) nutzt:
- **HTTP-Ports:** `7860/http` (Gradio WebUI), `8188/http` (ComfyUI), `8888/http` (JupyterLab Dateimanager, `startJupyter: true`) und `22/tcp` (SSH)
- **CUDA-Filter:** `allowedCudaVersions: ["12.8", "12.9", "13.0", "13.1", "13.2"]` (passend zu `torch 2.11.0+cu128` im Volume-venv)
- **Autostart-Kommando:**
  ```bash
  rm -f /workspace/logs/*.pid; [ -x /workspace/start.sh ] && /workspace/start.sh & exec /start.sh
  ```
- `/start.sh` aus dem Runpod-PyTorch-Image startet bei gesetztem `JUPYTER_PASSWORD` automatisch JupyterLab auf Port `8888` mit Arbeitsverzeichnis `/workspace`; `start.sh` prüft Port `8888` am Ende als Fallback nach.
- Nach dem Bootstrap startet `start.sh` bei jedem Pod-Start automatisch ComfyUI auf `0.0.0.0:8188`, wartet auf `http://127.0.0.1:8188/system_stats` (Timeout `360s`) und startet danach `/workspace/venv/bin/python /workspace/webui/app.py` auf `0.0.0.0:7860`.
- Für den reinen Browser-Betrieb ohne Antigravity: unter **Storage → `flux-anatomy-vol` → Deploy** die GPU wählen, oben über **Change Template → My Templates → `flux-anatomy-inpaint`** das Custom Template auswählen, deployen und nach ~30–60 s Port `7860` (Web-UI), `8188` (ComfyUI) bzw. `8888` (JupyterLab) im Runpod-Proxy öffnen; nach Abschluss Pod terminieren (Volume bleibt erhalten).

## 3. Verifizierter API-Workflow (`workflows/flux_fill_anatomy_api.json`)
Alle 25 Nodes (`"1"`–`"25"`) wurden gegen den echten `/object_info`-Dump von ComfyUI (`docs/object_info_filtered.json`) geprüft:

1. **Bild & Auto-Maskierung:** `LoadImage` (`1`) → `DownloadAndLoadFlorence2Model` (`2`, `microsoft/Florence-2-large`, `bf16`) → `Florence2Run` (`3`, `caption_to_phrase_grounding`) → `Florence2toCoordinates` (`5`) + `DownloadAndLoadSAM2Model` (`4`, `sam2.1_hiera_base_plus.safetensors`, `single_image`, `cuda`, `bf16`) → `Sam2Segmentation` (`6`).
2. **Masken-Nachbearbeitung & Vorschau:** `GrowMask` (`7`) → `MaskToImage` (`8`) → `ImageBlur` (`9`, `blur_radius` `1..31`, da ComfyUI keinen separaten `MaskBlur`-Node besitzt; bei `Mask-Blur = 0` von `webui/app.py` dynamisch umgangen) → `ImageToMask` (`10`) + `PreviewImage` (`25`, Masken-Vorschau).
3. **Crop & FLUX.1-Fill-Inpainting:** `InpaintCropImproved` (`11`, `1024x1024`, `gpu (much faster)`) + `UNETLoader` (`12`, `flux1-fill-dev-fp8.safetensors`, `fp8_e4m3fn`) + `DualCLIPLoader` (`13`, `clip_l.safetensors` + `t5xxl_fp8_e4m3fn.safetensors`, `flux`) + `VAELoader` (`14`, `ae.safetensors`) + bis zu 3 verkettete `LoraLoader`-Nodes (`15` → `151` → `152`; leere Slots und Slots mit Stärke `0.0` werden automatisch übersprungen, bei 0 aktiven LoRAs werden `12`/`13` direkt verbunden) → `DifferentialDiffusion` (`16`) + `CLIPTextEncode` (`17` Positiv, `18` Negativ leer) + `FluxGuidance` (`19`, `30.0`) → `InpaintModelConditioning` (`20`) → `KSampler` (`21`, `euler`, `simple`, `28` Steps, `cfg=1.0`) → `VAEDecode` (`22`) → `InpaintStitchImproved` (`23`) → `SaveImage` (`24`).

`webui/app.py` lädt das hochgeladene Bild vorab via `POST /upload/image`, prüft den gebauten Graphen vor jedem `POST /prompt` live gegen `GET /object_info` und gibt Validierungs- oder Ausführungsfehler direkt im UI-Statusfeld aus.

## 4. Modi, Multi-LoRA & erweiterte Steuerung in `webui/app.py`
`webui/app.py` bietet zwei explizite Modi über ein Radio-Auswahlfeld:

- **Outfit-Tausch** (Preset: `Masken-Ziel = clothing`, `Mask-Grow = 12`, `Mask-Blur = 8`): Erweitert den Benutzer-Prompt um Kleidungskontext (`fully clothed person wearing ..., realistic fabric texture, natural folds, consistent lighting`).
- **Anatomie-Reparatur** (Preset: `Masken-Ziel = hands`, `Mask-Grow = 8`, `Mask-Blur = 6`): Erweitert den Benutzer-Prompt um anatomische Korrektheit (`..., anatomically correct <target>, natural proportions, realistic skin texture, consistent lighting`; bei `hand`/`finger` zusätzlich `five fingers per hand, correct finger joints`).

**Multi-LoRA (3 Slots):**
- In der UI stehen drei unabhängige LoRA-Dropdowns (`LoRA 1–3`) mit eigenem Stärke-Regler (`Stärke 1–3`, `0.0–2.0`) zur Verfügung.
- Der gemeinsame Button **LoRAs aktualisieren** scannt `/workspace/ComfyUI/models/loras/` neu und behält bereits gewählte gültige LoRAs in allen drei Slots bei.
- Aktive Slots (`!= "None"` und `Stärke != 0.0`) werden sequenziell als `LoraLoader`-Kette (`UNETLoader`/`DualCLIPLoader` → `15` → `151` → `152` → `DifferentialDiffusion` & beide `CLIPTextEncode`-Nodes) verdrahtet.

Unter **Erweitert** steuert die Web-UI direkt:
- **Steps** (`10–50`, Standard `28`) → `KSampler` (Node `21`)
- **FluxGuidance** (`1.0–50.0`, Standard `30.0`) → `FluxGuidance` (Node `19`)
- **Objekt-Index** (leer = alle erkannten Objekte, z. B. `0` oder `0,1`) → `Florence2toCoordinates` (Node `5`)

*(Hinweis: Ein Negativ-Prompt hat bei FLUX mit `cfg=1.0` keine Wirkung und wird daher bewusst nicht in der UI angeboten.)*

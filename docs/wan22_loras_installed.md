# Wan 2.2 I2V-A14B LoRAs — Installierte Übersicht

## Ordnerstruktur unter `/workspace/ComfyUI/models/loras/`

- `wan22/high/` — LoRAs für den **High-Noise-Expert** (erste Hälfte der Steps: Grobbewegung, Pose, Körperphysik, Komposition)
- `wan22/low/` — LoRAs für den **Low-Noise-Expert** (zweite Hälfte der Steps: Anatomie-Details, Hauttextur, Schärfe, Filmrealismus)
- Root (`/workspace/ComfyUI/models/loras/`) — bestehende Speed- und Qwen-LoRAs bleiben unverändert (`wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors`, `wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors`, `chatrlabs-omni-lora-v0.1-bf16.safetensors`, `chatrlabs-omni-turbo-8step-fp32.safetensors`).

## Installierte Wan-2.2-I2V-A14B-LoRAs

| Dateiname | Pfad / Rolle | Größe | Empfohlene Stärke | Exakte Triggerwörter (`trainedWords`) | Civitai-Quelle |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `DR34ML4Y_I2V_14B_HIGH_V2.safetensors` | `wan22/high/` — Anatomie-Allrounder (HIGH) | 292.6 MB | `0.65 – 0.70` | `m15510n4ry`, `bl0wj0b`, `c0wg1rl`, `d0gg1e`, `d0ubl3_bj` | [Model 1811313 / Version 2553151](https://civitai.com/models/1811313) |
| `DR34ML4Y_I2V_14B_LOW_V2.safetensors` | `wan22/low/` — Anatomie-Allrounder (LOW) | 292.6 MB | `0.50` | `m15510n4ry`, `bl0wj0b`, `d0gg1e`, `c0wg1rl`, `d0ubl3_bj` | [Model 1811313 / Version 2553271](https://civitai.com/models/1811313) |
| `BounceHighWan2_2.safetensors` | `wan22/high/` — Körperphysik / Bewegung (HIGH) | 292.6 MB | `0.55` | `her breasts are bouncing` | [Model 1343431 / Version 2191217](https://civitai.com/models/1343431) |
| `Wan2.2-I2V-Low-MysticXXX.safetensors` | `wan22/low/` — Feindetails & NSFW-Schärfe (LOW) | 292.6 MB | `0.30 – 0.40` | *(keine)* | [Model 1295758 / Version 2300349](https://civitai.com/models/1295758) |
| `W25_Realistic_I2V_LOW_v2.safetensors` | `wan22/low/` — Hauttextur & Realismus (LOW) | 1170.1 MB | `0.30 – 0.35` | *(keine)* | [Model 2001317 / Version 2272164](https://civitai.com/models/2001317) |

## Stärke-Budgets & UI-Presets

- **Budget-Regeln:** Summe High-Noise Extra-LoRAs `<= 1.30`, Summe Low-Noise Extra-LoRAs `<= 1.00`.
- **LightX2V Low-Noise Speed-LoRA (`wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors`):** Standard `0.60` (statt `1.00`), um feine Hautporen und Texturen nicht plattzubügeln.
- **Presets in `webui/app.py`:**
  - **Pur (keine Extra-LoRAs):** keine Extra-LoRAs, LightX2V Low = `0.60`
  - **Realismus & Anatomie (Empfohlen):** High: `DR34ML4Y_I2V_14B_HIGH_V2` (`0.70`) | Low: `DR34ML4Y_I2V_14B_LOW_V2` (`0.50`) + `W25_Realistic_I2V_LOW_v2` (`0.35`) | LightX2V Low = `0.60`
  - **Anatomie + Physik:** High: `DR34ML4Y_I2V_14B_HIGH_V2` (`0.65`) + `BounceHighWan2_2` (`0.55`) | Low: `DR34ML4Y_I2V_14B_LOW_V2` (`0.50`) + `W25_Realistic_I2V_LOW_v2` (`0.30`) | LightX2V Low = `0.60`

"""Auto-download Qwen-Image-2.1, Wan 2.2 I2V 14B FP8, and curated Civitai LoRAs to /workspace."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

WORKSPACE_DIR = Path(os.environ.get("WORKSPACE_DIR", "/workspace"))
MODELS_DIR = WORKSPACE_DIR / "ComfyUI" / "models"
DL_TMP_DIR = WORKSPACE_DIR / ".cache" / "dl_tmp"
MIN_BYTES = 10 * 1024 * 1024  # 10 MB sanity floor

HF_ASSETS_QWEN: list[tuple[str, str, str, str]] = [
    (
        "Comfy-Org/Qwen-Image-2.1",
        "qwen_image_2.1_bf16.safetensors",
        "diffusion_models/qwen_image_2.1_bf16.safetensors",
        "",
    ),
    (
        "Comfy-Org/Qwen-Image-2.1",
        "qwen3vl_8b_int8_convrot.safetensors",
        "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
        "",
    ),
    (
        "Comfy-Org/Qwen-Image-2.1",
        "qwen_image_2.1_vae_bf16.safetensors",
        "vae/qwen_image_2.1_vae_bf16.safetensors",
        "",
    ),
    (
        "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1",
        "chatrlabs-omni-lora-v0.1-bf16.safetensors",
        "loras/chatrlabs-omni-lora-v0.1-bf16.safetensors",
        "non_turbo",
    ),
    (
        "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1",
        "chatrlabs-omni-turbo-8step-fp32.safetensors",
        "loras/chatrlabs-omni-turbo-8step-fp32.safetensors",
        "turbo",
    ),
]

HF_ASSETS_QWEN_INT8: list[tuple[str, str, str, str]] = [
    (
        "Comfy-Org/Qwen-Image-2.1",
        "qwen_image_2.1_int8_convrot.safetensors",
        "diffusion_models/qwen_image_2.1_int8_convrot.safetensors",
        "",
    ),
]

HF_ASSETS_WAN22: list[tuple[str, str, str, str]] = [
    (
        "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
        "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
        "diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
        "",
    ),
    (
        "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
        "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
        "diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
        "",
    ),
    (
        "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
        "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        "",
    ),
    (
        "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
        "wan_2.1_vae.safetensors",
        "vae/wan_2.1_vae.safetensors",
        "",
    ),
    (
        "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
        "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
        "loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
        "",
    ),
    (
        "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
        "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
        "loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
        "",
    ),
]

CIVITAI_WAN22_LORAS: list[tuple[str, str]] = [
    (
        "loras/wan22/high/DR34ML4Y_I2V_14B_HIGH_V2.safetensors",
        "https://civitai.com/api/download/models/2553151",
    ),
    (
        "loras/wan22/low/DR34ML4Y_I2V_14B_LOW_V2.safetensors",
        "https://civitai.com/api/download/models/2553271",
    ),
    (
        "loras/wan22/high/BounceHighWan2_2.safetensors",
        "https://civitai.com/api/download/models/2191217",
    ),
    (
        "loras/wan22/low/Wan2.2-I2V-Low-MysticXXX.safetensors",
        "https://civitai.com/api/download/models/2300349",
    ),
    (
        "loras/wan22/low/W25_Realistic_I2V_LOW_v2.safetensors",
        "https://civitai.com/api/download/models/2272164?fileId=2164208",
    ),
]


def log(msg: str) -> None:
    print(f"[download_models] {msg}", flush=True)


def is_enabled(env_name: str, default: str = "1") -> bool:
    return os.environ.get(env_name, default).strip().lower() not in ("0", "false", "no", "off")


def resolve_hf_repo_path(repo_id: str, wanted_filename: str, fallback_hint: str = "") -> str:
    url = f"https://huggingface.co/api/models/{repo_id}/tree/main?recursive=true"
    req = urllib.request.Request(url, headers={"User-Agent": "runpod-qwen-wan22/1.0"})
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if hf_token:
        req.add_header("Authorization", f"Bearer {hf_token}")
    with urllib.request.urlopen(req, timeout=30) as resp:
        items = json.loads(resp.read().decode("utf-8"))

    files = [item["path"] for item in items if item.get("type") == "file"]
    for path in files:
        if os.path.basename(path) == wanted_filename:
            return path

    safetensors = [path for path in files if path.lower().endswith(".safetensors")]
    if fallback_hint:
        hint_l = fallback_hint.lower()
        if hint_l == "non_turbo":
            candidates = [p for p in safetensors if "turbo" not in p.lower()]
        else:
            candidates = [p for p in safetensors if hint_l in p.lower()]
        if candidates:
            return candidates[0]

    raise FileNotFoundError(
        f"Could not resolve '{wanted_filename}' (hint='{fallback_hint}') in '{repo_id}'"
    )


def download_hf_file(
    repo_id: str,
    wanted_filename: str,
    dest_path: Path,
    fallback_hint: str = "",
) -> None:
    if not dest_path.parent.is_dir():
        raise FileNotFoundError(f"Destination directory missing: {dest_path.parent}")

    if dest_path.is_file() and dest_path.stat().st_size >= MIN_BYTES:
        log(f"SKIP (exists, {dest_path.stat().st_size} bytes): {dest_path}")
        return

    repo_path = resolve_hf_repo_path(repo_id, wanted_filename, fallback_hint)
    log(f"Resolved {repo_id} -> {repo_path}")

    stage_dir = DL_TMP_DIR / f"stage_{dest_path.name}"
    hf_cache_dir = DL_TMP_DIR / "hf_cache"
    part_path = Path(f"{dest_path}.part")

    shutil.rmtree(stage_dir, ignore_errors=True)
    shutil.rmtree(hf_cache_dir, ignore_errors=True)
    if part_path.exists():
        part_path.unlink()

    stage_dir.mkdir(parents=True, exist_ok=True)
    hf_cache_dir.mkdir(parents=True, exist_ok=True)

    hf_bin = "/opt/venv/bin/hf" if Path("/opt/venv/bin/hf").is_file() else shutil.which("hf")
    downloaded = False

    if hf_bin:
        log(f"Downloading {repo_id}/{repo_path} via hf...")
        env = os.environ.copy()
        env["HF_XET_HIGH_PERFORMANCE"] = "1"
        env["HF_HUB_DISABLE_TELEMETRY"] = "1"
        env["HF_HUB_CACHE"] = str(hf_cache_dir)
        proc = subprocess.run(
            [hf_bin, "download", repo_id, repo_path, "--local-dir", str(stage_dir)],
            env=env,
            check=False,
        )
        staged_file = stage_dir / repo_path
        if proc.returncode == 0 and staged_file.is_file() and staged_file.stat().st_size >= MIN_BYTES:
            shutil.move(str(staged_file), str(part_path))
            os.replace(part_path, dest_path)
            downloaded = True

    shutil.rmtree(stage_dir, ignore_errors=True)
    shutil.rmtree(hf_cache_dir, ignore_errors=True)

    if not downloaded:
        url = f"https://huggingface.co/{repo_id}/resolve/main/{repo_path}"
        log(f"Downloading {url} via curl -fL fallback...")
        cmd = ["curl", "-fL", "--retry", "3", "--retry-delay", "5"]
        hf_token = os.environ.get("HF_TOKEN", "").strip()
        if hf_token:
            cmd.extend(["-H", f"Authorization: Bearer {hf_token}"])
        cmd.extend([url, "-o", str(part_path)])
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0 or not part_path.is_file() or part_path.stat().st_size < MIN_BYTES:
            if part_path.exists():
                part_path.unlink()
            raise RuntimeError(f"Download failed for {repo_id}/{repo_path}")
        os.replace(part_path, dest_path)

    log(f"Saved {dest_path} ({dest_path.stat().st_size} bytes)")


def download_civitai_file(dest_path: Path, base_url: str, api_key: str) -> None:
    if not dest_path.parent.is_dir():
        raise FileNotFoundError(f"Destination directory missing: {dest_path.parent}")

    if dest_path.is_file() and dest_path.stat().st_size >= MIN_BYTES:
        log(f"SKIP (exists, {dest_path.stat().st_size} bytes): {dest_path}")
        return

    sep = "&" if "?" in base_url else "?"
    auth_url = f"{base_url}{sep}token={api_key}"
    part_path = Path(f"{dest_path}.part")
    if part_path.exists():
        part_path.unlink()

    log(f"Downloading Civitai LoRA -> {dest_path}")
    proc = subprocess.run(
        [
            "curl",
            "-fL",
            "--silent",
            "--show-error",
            "--retry",
            "3",
            "--retry-delay",
            "5",
            "--connect-timeout",
            "30",
            "-o",
            str(part_path),
            auth_url,
        ],
        check=False,
    )
    if proc.returncode != 0 or not part_path.is_file():
        if part_path.exists():
            part_path.unlink()
        raise RuntimeError(f"Civitai download failed for {dest_path.name}")

    sz = part_path.stat().st_size
    if sz < MIN_BYTES:
        part_path.unlink()
        raise RuntimeError(f"Downloaded file too small ({sz} bytes) for {dest_path.name}")

    with part_path.open("rb") as fh:
        head = fh.read(64).lstrip(b"\x00 \t\r\n")
    if head.startswith(b"<"):
        part_path.unlink()
        raise RuntimeError(
            f"Civitai returned HTML instead of safetensors for {dest_path.name} (check CIVITAI_API_KEY)"
        )

    os.replace(part_path, dest_path)
    log(f"Saved {dest_path} ({sz} bytes)")


def main() -> int:
    if not WORKSPACE_DIR.is_dir() or not os.access(WORKSPACE_DIR, os.W_OK):
        log(f"ERROR: {WORKSPACE_DIR} does not exist or is not writable.")
        return 1

    for sub in (
        "diffusion_models",
        "text_encoders",
        "vae",
        "loras",
        "loras/wan22/high",
        "loras/wan22/low",
    ):
        (MODELS_DIR / sub).mkdir(parents=True, exist_ok=True)
    DL_TMP_DIR.mkdir(parents=True, exist_ok=True)

    hf_jobs: list[tuple[str, str, str, str]] = []
    if is_enabled("DOWNLOAD_QWEN", "1"):
        hf_jobs.extend(HF_ASSETS_QWEN)
        if is_enabled("DOWNLOAD_QWEN_INT8", "1"):
            hf_jobs.extend(HF_ASSETS_QWEN_INT8)
    if is_enabled("DOWNLOAD_WAN22", "1"):
        hf_jobs.extend(HF_ASSETS_WAN22)

    for repo_id, wanted, rel_dest, hint in hf_jobs:
        download_hf_file(repo_id, wanted, MODELS_DIR / rel_dest, hint)

    if is_enabled("DOWNLOAD_CIVITAI_LORAS", "1"):
        civitai_key = os.environ.get("CIVITAI_API_KEY", "").strip()
        if not civitai_key:
            log("WARN: CIVITAI_API_KEY not set; skipping 5 curated Wan 2.2 Civitai LoRAs.")
        else:
            for rel_dest, base_url in CIVITAI_WAN22_LORAS:
                download_civitai_file(MODELS_DIR / rel_dest, base_url, civitai_key)

    shutil.rmtree(DL_TMP_DIR, ignore_errors=True)
    DL_TMP_DIR.mkdir(parents=True, exist_ok=True)
    log("Model verification & auto-download completed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

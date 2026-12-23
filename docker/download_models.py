"""Auto-download Qwen-Image-2.1 and MiniMax H3 (10Eros-Max v1.0) models to /workspace."""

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

KNOWN_SIZES: dict[str, int] = {
    "10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors": 22893198448,
    "10Eros_Max_raw_v1.0_ref2va_int8.safetensors": 20197375416,
    "qwen3vl_32b_h3_ultra_uncensored_heretic_int8_convrot.safetensors": 26363476151,
    "minimax_h3_video_vae_fp16.safetensors": 5207808496,
    "minimax_h3_audio_vae_fp32.safetensors": 605254808,
    "minimax_h3_latent_upscaler_3d_v1_bf16.safetensors": 690592992,
    "det_10g.onnx": 16923827,
    "w600k_r50.onnx": 174383860,
    "inswapper_128.onnx": 554253681,
    "GFPGANv1.4.onnx": 340256686,
}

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

HF_ASSETS_H3: list[tuple[str, str, str, str]] = [
    (
        "TenStrip/10Eros-Max",
        "10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors",
        "diffusion_models/10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors",
        "",
    ),
    (
        "ethanfel/Qwen3-VL-32B-Ultra-Heretic-H3-ComfyUI-INT8-ConvRot",
        "qwen3vl_32b_h3_ultra_uncensored_heretic_int8_convrot.safetensors",
        "text_encoders/qwen3vl_32b_h3_ultra_uncensored_heretic_int8_convrot.safetensors",
        "",
    ),
    (
        "Comfy-Org/MiniMax-H3",
        "minimax_h3_video_vae_fp16.safetensors",
        "vae/minimax_h3_video_vae_fp16.safetensors",
        "",
    ),
    (
        "Comfy-Org/MiniMax-H3",
        "minimax_h3_audio_vae_fp32.safetensors",
        "vae/minimax_h3_audio_vae_fp32.safetensors",
        "",
    ),
    (
        "Comfy-Org/MiniMax-H3",
        "minimax_h3_latent_upscaler_3d_v1_bf16.safetensors",
        "latent_upscale_models/minimax_h3_latent_upscaler_3d_v1_bf16.safetensors",
        "",
    ),
]

HF_ASSETS_H3_RAW: list[tuple[str, str, str, str]] = [
    (
        "TenStrip/10Eros-Max",
        "10Eros_Max_raw_v1.0_ref2va_int8.safetensors",
        "diffusion_models/10Eros_Max_raw_v1.0_ref2va_int8.safetensors",
        "",
    ),
]

HF_ASSETS_FACE_FIX: list[tuple[str, str, str, str]] = [
    ("Aitrepreneur/insightface", "det_10g.onnx", "face_fix/det_10g.onnx", ""),
    ("Aitrepreneur/insightface", "w600k_r50.onnx", "face_fix/w600k_r50.onnx", ""),
    ("Aitrepreneur/insightface", "inswapper_128.onnx", "face_fix/inswapper_128.onnx", ""),
    ("Neus/GFPGANv1.4", "GFPGANv1.4.onnx", "face_fix/GFPGANv1.4.onnx", ""),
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

    expected_bytes = KNOWN_SIZES.get(wanted_filename)
    min_ok_bytes = int(expected_bytes * 0.98) if expected_bytes else MIN_BYTES
    if dest_path.is_file() and dest_path.stat().st_size >= min_ok_bytes:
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
        if proc.returncode == 0 and staged_file.is_file() and staged_file.stat().st_size >= min_ok_bytes:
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
        if proc.returncode != 0 or not part_path.is_file() or part_path.stat().st_size < min_ok_bytes:
            if part_path.exists():
                part_path.unlink()
            raise RuntimeError(f"Download failed for {repo_id}/{repo_path}")
        os.replace(part_path, dest_path)

    log(f"Saved {dest_path} ({dest_path.stat().st_size} bytes)")


def main() -> int:
    if not WORKSPACE_DIR.is_dir() or not os.access(WORKSPACE_DIR, os.W_OK):
        log(f"ERROR: {WORKSPACE_DIR} does not exist or is not writable.")
        return 1

    for sub in (
        "diffusion_models",
        "text_encoders",
        "vae",
        "loras",
        "latent_upscale_models",
        "face_fix",
    ):
        (MODELS_DIR / sub).mkdir(parents=True, exist_ok=True)
    DL_TMP_DIR.mkdir(parents=True, exist_ok=True)

    hf_jobs: list[tuple[str, str, str, str]] = []
    if is_enabled("DOWNLOAD_QWEN", "1"):
        hf_jobs.extend(HF_ASSETS_QWEN)
        if is_enabled("DOWNLOAD_QWEN_INT8", "1"):
            hf_jobs.extend(HF_ASSETS_QWEN_INT8)
    if is_enabled("DOWNLOAD_H3", "1"):
        hf_jobs.extend(HF_ASSETS_H3)
        if is_enabled("DOWNLOAD_H3_RAW", "1"):
            hf_jobs.extend(HF_ASSETS_H3_RAW)
    if is_enabled("DOWNLOAD_FACE_FIX", "1"):
        hf_jobs.extend(HF_ASSETS_FACE_FIX)

    for repo_id, wanted, rel_dest, hint in hf_jobs:
        download_hf_file(repo_id, wanted, MODELS_DIR / rel_dest, hint)

    shutil.rmtree(DL_TMP_DIR, ignore_errors=True)
    DL_TMP_DIR.mkdir(parents=True, exist_ok=True)
    log("Model verification & auto-download completed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

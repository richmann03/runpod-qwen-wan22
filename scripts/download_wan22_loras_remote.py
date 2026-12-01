"""Safely download the 5 curated Wan 2.2 I2V-A14B LoRAs onto the Runpod Pod via SSH + .part."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
from pathlib import Path

from scripts.curate_wan22_loras import load_civitai_api_key

SSH_TARGET = "root@213.173.104.92"
SSH_PORT = "32191"

DOWNLOADS: list[tuple[str, str]] = [
    (
        "/workspace/ComfyUI/models/loras/wan22/high/DR34ML4Y_I2V_14B_HIGH_V2.safetensors",
        "https://civitai.com/api/download/models/2553151",
    ),
    (
        "/workspace/ComfyUI/models/loras/wan22/low/DR34ML4Y_I2V_14B_LOW_V2.safetensors",
        "https://civitai.com/api/download/models/2553271",
    ),
    (
        "/workspace/ComfyUI/models/loras/wan22/high/BounceHighWan2_2.safetensors",
        "https://civitai.com/api/download/models/2191217",
    ),
    (
        "/workspace/ComfyUI/models/loras/wan22/low/Wan2.2-I2V-Low-MysticXXX.safetensors",
        "https://civitai.com/api/download/models/2300349",
    ),
    (
        "/workspace/ComfyUI/models/loras/wan22/low/W25_Realistic_I2V_LOW_v2.safetensors",
        "https://civitai.com/api/download/models/2272164?fileId=2164208",
    ),
]


def build_remote_script() -> str:
    """Build the remote bash script reading CIVITAI_API_KEY from stdin line 1."""
    lines = [
        "set -euo pipefail",
        'if [ -z "${CIVITAI_API_KEY:-}" ]; then echo "ERROR: Empty CIVITAI_API_KEY" >&2; exit 1; fi',
        'if [ ! -d /workspace ]; then echo "ERROR: /workspace missing" >&2; exit 1; fi',
        "FREE_GB=$(df -BG --output=avail /workspace | tail -n 1 | tr -dc '0-9')",
        'echo "Free space on /workspace: ${FREE_GB}G"',
        'if [ "${FREE_GB:-0}" -lt 15 ]; then echo "ERROR: Less than 15 GB free on /workspace" >&2; exit 1; fi',
        "mkdir -p /workspace/ComfyUI/models/loras/wan22/high /workspace/ComfyUI/models/loras/wan22/low",
        "download_lora() {",
        '  local dest="$1"',
        '  local base_url="$2"',
        '  if [ -f "$dest" ]; then',
        '    local existing_size',
        '    existing_size=$(stat -c%s "$dest")',
        '    if [ "$existing_size" -ge 10485760 ]; then',
        '      echo "SKIP (exists, ${existing_size} bytes): $dest"',
        "      return 0",
        "    fi",
        "  fi",
        '  local auth_url',
        '  if [[ "$base_url" == *"?"* ]]; then',
        '    auth_url="${base_url}&token=${CIVITAI_API_KEY}"',
        "  else",
        '    auth_url="${base_url}?token=${CIVITAI_API_KEY}"',
        "  fi",
        '  local part="${dest}.part"',
        '  rm -f "$part"',
        '  echo "Downloading -> $dest"',
        '  curl -fL --silent --show-error --retry 3 --retry-delay 5 --connect-timeout 30 -o "$part" "$auth_url"',
        '  local sz',
        '  sz=$(stat -c%s "$part")',
        '  if [ "$sz" -lt 10485760 ]; then',
        '    echo "ERROR: File too small (${sz} bytes) for $dest" >&2',
        '    rm -f "$part"',
        "    exit 1",
        "  fi",
        '  local first_char',
        '  first_char=$(head -c 1 "$part" | tr -d "\\0" || true)',
        '  if [ "$first_char" = "<" ]; then',
        '    echo "ERROR: Downloaded HTML instead of safetensors for $dest" >&2',
        '    rm -f "$part"',
        "    exit 1",
        "  fi",
        '  mv -f "$part" "$dest"',
        '  echo "OK (${sz} bytes): $dest"',
        "}",
    ]
    for dest, url in DOWNLOADS:
        lines.append(f'download_lora "{dest}" "{url}"')
    lines.extend(
        [
            'echo "=== HIGH ==="',
            "ls -lh /workspace/ComfyUI/models/loras/wan22/high",
            'echo "=== LOW ==="',
            "ls -lh /workspace/ComfyUI/models/loras/wan22/low",
            'echo "=== ROOT LORAS (unchanged) ==="',
            "ls -lh /workspace/ComfyUI/models/loras",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download curated Wan 2.2 LoRAs to Pod.")
    parser.add_argument(
        "--target",
        default=os.environ.get("SSH_TARGET", SSH_TARGET),
        help="SSH target (user@host)",
    )
    parser.add_argument(
        "--port",
        default=os.environ.get("SSH_PORT", SSH_PORT),
        help="SSH TCP port",
    )
    args = parser.parse_args()
    api_key = load_civitai_api_key(Path(".env"))
    payload = f"CIVITAI_API_KEY={shlex.quote(api_key)}\n" + build_remote_script()
    proc = subprocess.run(
        [
            "ssh",
            "-o",
            "StrictHostKeyChecking=accept-new",
            args.target,
            "-p",
            str(args.port),
            "bash -s",
        ],
        input=payload.encode("utf-8"),
        check=False,
    )
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()

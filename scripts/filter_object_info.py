"""Filter ComfyUI /object_info dump for relevant workflow nodes."""

from __future__ import annotations

import json
from pathlib import Path

INPUT_PATH = Path("docs/object_info.json")
OUTPUT_PATH = Path("docs/object_info_filtered.json")

KEYWORDS = [
    "LoadImage",
    "SaveImage",
    "Florence2",
    "SAM2",
    "GrowMask",
    "MaskBlur",
    "MaskToImage",
    "InpaintCrop",
    "InpaintStitch",
    "DifferentialDiffusion",
    "InpaintModelConditioning",
    "UNETLoader",
    "DualCLIPLoader",
    "VAELoader",
    "LoraLoader",
    "CLIPTextEncode",
    "FluxGuidance",
    "KSampler",
    "VAEDecode",
    "ImageBlur",
    "ImageToMask",
    "PreviewImage",
]


def main() -> None:
    data = json.loads(INPUT_PATH.read_text(encoding="utf-8"))
    lowered = [kw.lower() for kw in KEYWORDS]

    filtered: dict[str, dict] = {}
    for node_name in sorted(data):
        name_low = node_name.lower()
        if any(kw in name_low for kw in lowered):
            node = data[node_name]
            filtered[node_name] = {
                "display_name": node.get("display_name"),
                "category": node.get("category"),
                "input": node.get("input", {}),
                "output": node.get("output", []),
                "output_is_list": node.get("output_is_list", []),
                "output_name": node.get("output_name", []),
            }

    OUTPUT_PATH.write_text(
        json.dumps(filtered, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    for node_name in filtered:
        print(node_name)


if __name__ == "__main__":
    main()

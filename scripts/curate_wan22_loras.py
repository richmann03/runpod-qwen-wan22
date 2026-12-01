"""Curate Wan 2.2 I2V-A14B LoRAs from the Civitai API across anatomy, physics, and skin detail roles."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import requests

CIVITAI_MODELS_URL = "https://civitai.com/api/v1/models"
ENV_PATH = Path(".env")
OUTPUT_PATH = Path(
    r"C:\Users\richa\.gemini\antigravity\brain\99ec93c4-1ea9-4e74-bae6-7ed3b3b4dfed\scratch\civitai_wan22_candidates.json"
)

EXCLUDED_KEYWORDS = (
    "wan 2.1",
    "wan2.1",
    "wan21",
    "5b",
    "1.3b",
    "sdxl",
    "flux",
    "pony",
    "illustrious",
    "qwen",
    "hunyuan",
    "ltx",
    "lightx2v",
    "lightning",
    "distill",
    "4step",
    "4-step",
    "8step",
    "8-step",
    "turbo",
)


def load_civitai_api_key(env_path: Path = ENV_PATH) -> str:
    """Load CIVITAI_API_KEY from .env or environment without printing it."""
    if env_path.is_file():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key.strip() == "CIVITAI_API_KEY":
                cleaned = value.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned
    env_val = os.environ.get("CIVITAI_API_KEY", "").strip()
    if not env_val:
        raise RuntimeError("CIVITAI_API_KEY nicht in .env oder Umgebung gefunden.")
    return env_val


def fetch_models(
    session: requests.Session, params: dict[str, Any]
) -> list[dict[str, Any]]:
    """Query Civitai /api/v1/models and return the items list."""
    resp = session.get(CIVITAI_MODELS_URL, params=params, timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    items = payload.get("items", [])
    return items if isinstance(items, list) else []


def is_wan22_i2v_a14b(
    base_model: str, version_name: str, filename: str, model_name: str
) -> bool:
    """Strictly check that a version/file targets Wan 2.2 I2V-A14B and not 2.1, T2V-only, 5B, or 1.3B."""
    bm = (base_model or "").lower().strip()
    vn = (version_name or "").lower()
    fn = (filename or "").lower()
    mn = (model_name or "").lower()
    combined = f"{bm} | {vn} | {fn} | {mn}"

    for bad in EXCLUDED_KEYWORDS:
        if bad in bm or bad in vn or bad in fn:
            return False

    # Reject pure T2V unless explicitly combined with I2V
    has_t2v = "t2v" in bm or "t2v" in vn or "t2v" in fn
    has_i2v = "i2v" in bm or "i2v" in vn or "i2v" in fn
    if has_t2v and not has_i2v:
        return False

    # Strict baseModel match for Wan 2.2 I2V-A14B
    if "2.2" in bm and "i2v" in bm and ("a14b" in bm or "14b" in bm):
        return True

    # Generic Wan 2.2 baseModel allowed only when version/filename/model explicitly marks I2V + A14B/14B or I2V
    if "wan" in bm and "2.2" in bm and has_i2v:
        if "a14b" in combined or "14b" in combined or "high" in vn or "low" in vn or "high" in fn or "low" in fn:
            return True

    return False


def classify_noise_target(filename: str, version_name: str) -> str:
    """Classify a file as HIGH, LOW, or UNKNOWN based on filename and version name."""
    fn = (filename or "").lower()
    vn = (version_name or "").lower()

    high_patterns = (
        r"\bhigh\b",
        r"high[_\-\s]?noise",
        r"highnoise",
        r"[_\-]hn\b",
        r"[_\-]hi\b",
        r"wan2\.?2.*high",
    )
    low_patterns = (
        r"\blow\b",
        r"low[_\-\s]?noise",
        r"lownoise",
        r"[_\-]ln\b",
        r"[_\-]lo\b",
        r"wan2\.?2.*low",
    )

    fn_high = any(re.search(pat, fn) for pat in high_patterns)
    fn_low = any(re.search(pat, fn) for pat in low_patterns)
    if fn_high and not fn_low:
        return "HIGH"
    if fn_low and not fn_high:
        return "LOW"

    vn_high = any(re.search(pat, vn) for pat in high_patterns)
    vn_low = any(re.search(pat, vn) for pat in low_patterns)
    if vn_high and not vn_low:
        return "HIGH"
    if vn_low and not vn_high:
        return "LOW"

    return "UNKNOWN"


def classify_role(model_name: str, tags: list[str], filename: str, version_name: str) -> list[str]:
    """Assign candidate roles based on model metadata."""
    text = " ".join([model_name, " ".join(tags), filename, version_name]).lower()
    roles: list[str] = []
    if any(k in text for k in ("dr34ml4y", "anatomy", "nsfw", "all-in-one", "all in one", "nude", "body", "sex", "general")):
        roles.append("anatomy")
    if any(k in text for k in ("bounce", "bouncy", "jiggle", "physics", "motion", "walk", "breast", "hip", "ass", "boob", "sway")):
        roles.append("physics")
    if any(k in text for k in ("mystic", "instagirl", "skin", "realism", "realistic", "amateur", "detail", "texture", "pore", "photo", "iphone")):
        roles.append("skin_detail")
    if not roles:
        roles.append("other")
    return roles


def main() -> None:
    api_key = load_civitai_api_key()
    session = requests.Session()
    session.headers.update(
        {
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "runpod-wan22-curator/1.0",
        }
    )

    queries: list[tuple[str, dict[str, Any]]] = [
        ("broad_i2v_dl", {"types": "LORA", "nsfw": "true", "baseModels": "Wan Video 2.2 I2V-A14B", "sort": "Most Downloaded", "limit": 100}),
        ("broad_i2v_rated", {"types": "LORA", "nsfw": "true", "baseModels": "Wan Video 2.2 I2V-A14B", "sort": "Highest Rated", "limit": 100}),
        ("q_wan22", {"types": "LORA", "nsfw": "true", "query": "wan 2.2", "sort": "Most Downloaded", "limit": 100}),
        ("q_dr34ml4y", {"types": "LORA", "nsfw": "true", "query": "DR34ML4Y", "sort": "Most Downloaded", "limit": 50}),
        ("q_anatomy", {"types": "LORA", "nsfw": "true", "baseModels": "Wan Video 2.2 I2V-A14B", "query": "anatomy", "sort": "Most Downloaded", "limit": 50}),
        ("q_nsfw", {"types": "LORA", "nsfw": "true", "baseModels": "Wan Video 2.2 I2V-A14B", "query": "nsfw", "sort": "Most Downloaded", "limit": 50}),
        ("q_bounce", {"types": "LORA", "nsfw": "true", "query": "bounce", "sort": "Most Downloaded", "limit": 50}),
        ("q_bouncy", {"types": "LORA", "nsfw": "true", "query": "bouncy", "sort": "Most Downloaded", "limit": 50}),
        ("q_jiggle", {"types": "LORA", "nsfw": "true", "query": "jiggle", "sort": "Most Downloaded", "limit": 50}),
        ("q_physics", {"types": "LORA", "nsfw": "true", "query": "physics", "sort": "Most Downloaded", "limit": 50}),
        ("q_mysticxxx", {"types": "LORA", "nsfw": "true", "query": "MysticXXX", "sort": "Most Downloaded", "limit": 50}),
        ("q_instagirl", {"types": "LORA", "nsfw": "true", "query": "Instagirl", "sort": "Most Downloaded", "limit": 50}),
        ("q_skin", {"types": "LORA", "nsfw": "true", "query": "skin", "sort": "Most Downloaded", "limit": 50}),
        ("q_realism", {"types": "LORA", "nsfw": "true", "query": "realism", "sort": "Most Downloaded", "limit": 50}),
        ("q_amateur", {"types": "LORA", "nsfw": "true", "query": "amateur", "sort": "Most Downloaded", "limit": 50}),
    ]

    models_by_id: dict[int, dict[str, Any]] = {}
    observed_base_models: set[str] = set()
    query_stats: dict[str, int] = {}

    for label, params in queries:
        try:
            items = fetch_models(session, params)
            query_stats[label] = len(items)
            for item in items:
                mid = item.get("id")
                if isinstance(mid, int) and mid not in models_by_id:
                    models_by_id[mid] = item
                for mv in item.get("modelVersions") or []:
                    bm = mv.get("baseModel")
                    if bm and "wan" in bm.lower():
                        observed_base_models.add(bm)
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "?"
            query_stats[label] = -1
            print(f"[WARN] Query {label} HTTP {status}")

    candidates: list[dict[str, Any]] = []
    seen_file_keys: set[tuple[int, int, str]] = set()

    for model in models_by_id.values():
        mid = int(model["id"])
        model_name = model.get("name", "")
        stats = model.get("stats") or {}
        downloads = int(stats.get("downloadCount") or 0)
        thumbs_up = int(stats.get("thumbsUpCount") or 0)
        rating = float(stats.get("rating") or 0.0)
        tags = [str(t) for t in (model.get("tags") or [])]

        for mv in model.get("modelVersions") or []:
            vid = int(mv.get("id") or 0)
            vname = mv.get("name", "")
            base_model = mv.get("baseModel", "")
            trained_words = [str(w) for w in (mv.get("trainedWords") or [])]

            for f in mv.get("files") or []:
                fname = f.get("name", "")
                if not fname.lower().endswith(".safetensors"):
                    continue
                if not is_wan22_i2v_a14b(base_model, vname, fname, model_name):
                    continue

                fkey = (mid, vid, fname)
                if fkey in seen_file_keys:
                    continue
                seen_file_keys.add(fkey)

                size_kb = float(f.get("sizeKB") or 0.0)
                dl_url = f.get("downloadUrl") or mv.get("downloadUrl") or ""
                target = classify_noise_target(fname, vname)
                roles = classify_role(model_name, tags, fname, vname)

                candidates.append(
                    {
                        "model_id": mid,
                        "model_name": model_name,
                        "model_downloads": downloads,
                        "model_thumbs_up": thumbs_up,
                        "model_rating": rating,
                        "tags": tags,
                        "version_id": vid,
                        "version_name": vname,
                        "baseModel": base_model,
                        "trainedWords": trained_words,
                        "filename": fname,
                        "size_mb": round(size_kb / 1024.0, 1),
                        "target_folder": target,
                        "roles": roles,
                        "downloadUrl": dl_url,
                    }
                )

    candidates.sort(
        key=lambda c: (c["model_downloads"], c["model_thumbs_up"], c["model_rating"]),
        reverse=True,
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(
            {
                "query_stats": query_stats,
                "observed_wan_base_models": sorted(observed_base_models),
                "total_unique_models": len(models_by_id),
                "total_candidates": len(candidates),
                "candidates": candidates,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("Query stats:", json.dumps(query_stats))
    print("Observed Wan baseModels:", sorted(observed_base_models))
    print(f"Unique models fetched: {len(models_by_id)} | Filtered Wan 2.2 I2V-A14B files: {len(candidates)}")

    # Group by model_id for clean summary
    by_model: dict[int, list[dict[str, Any]]] = {}
    for c in candidates:
        by_model.setdefault(c["model_id"], []).append(c)

    print("\n=== TOP MODELS WITH HIGH + LOW PAIRS (ANATOMY / ALLROUNDER) ===")
    pair_count = 0
    for mid, files in sorted(
        by_model.items(),
        key=lambda kv: (kv[1][0]["model_downloads"], kv[1][0]["model_thumbs_up"]),
        reverse=True,
    ):
        targets = {f["target_folder"] for f in files}
        if "HIGH" in targets and "LOW" in targets:
            head = files[0]
            print(
                f"- [{mid}] {head['model_name']} | DL={head['model_downloads']} | Thumbs={head['model_thumbs_up']} | Tags={head['tags'][:6]}"
            )
            for f in files[:6]:
                print(
                    f"    * {f['target_folder']:7s} | {f['filename']} ({f['size_mb']} MB) | bm={f['baseModel']} | ver={f['version_name']} | triggers={f['trainedWords']}"
                )
            pair_count += 1
            if pair_count >= 12:
                break

    print("\n=== TOP HIGH-NOISE PHYSICS / MOTION CANDIDATES ===")
    phys_seen = 0
    for c in candidates:
        if c["target_folder"] == "HIGH" and "physics" in c["roles"]:
            print(
                f"- [{c['model_id']}] {c['model_name']} | DL={c['model_downloads']} | Thumbs={c['model_thumbs_up']} | {c['filename']} ({c['size_mb']} MB) | bm={c['baseModel']} | triggers={c['trainedWords']}"
            )
            phys_seen += 1
            if phys_seen >= 15:
                break

    print("\n=== TOP LOW-NOISE SKIN / REALISM / DETAIL CANDIDATES ===")
    low_seen = 0
    for c in candidates:
        if c["target_folder"] == "LOW" and "skin_detail" in c["roles"]:
            print(
                f"- [{c['model_id']}] {c['model_name']} | DL={c['model_downloads']} | Thumbs={c['model_thumbs_up']} | {c['filename']} ({c['size_mb']} MB) | bm={c['baseModel']} | triggers={c['trainedWords']}"
            )
            low_seen += 1
            if low_seen >= 20:
                break

    print("\n=== OTHER TOP LOW-NOISE OR UNKNOWN CANDIDATES (top 15) ===")
    other_seen = 0
    for c in candidates:
        if c["target_folder"] in ("LOW", "HIGH"):
            print(
                f"- [{c['model_id']}] {c['model_name']} | {c['target_folder']} | DL={c['model_downloads']} | {c['filename']} ({c['size_mb']} MB) | roles={c['roles']} | triggers={c['trainedWords']}"
            )
            other_seen += 1
            if other_seen >= 15:
                break


if __name__ == "__main__":
    main()

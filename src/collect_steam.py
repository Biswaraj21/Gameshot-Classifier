"""
src/collect_steam.py
─────────────────────
Source 2: Download official screenshots from the Steam Store CDN.
Uses the free public Steam Store API (no key needed).
Collects up to `max_images_per_game` screenshots per configured game.

Run:
    python src/collect_steam.py
"""

import os
import time
import yaml
import requests
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from PIL import Image
from io import BytesIO


# ── Config ────────────────────────────────────────────────────────────────────
CONFIG_PATH = Path(__file__).parent.parent / "configs" / "data_config.yaml"

STEAM_APP_DETAILS_URL = "https://store.steampowered.com/api/appdetails"
HEADERS = {"User-Agent": "GameShotClassifier/1.0 (research project)"}
DELAY_SECONDS = 1.5   # Steam rate limit: be polite


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


# ── Fetch screenshot URLs from Steam API ──────────────────────────────────────
def get_steam_screenshots(app_id: int) -> list[str]:
    """Return a list of full-size screenshot URLs for a Steam app."""
    try:
        resp = requests.get(
            STEAM_APP_DETAILS_URL,
            params={"appids": app_id, "filters": "screenshots"},
            headers=HEADERS,
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()

        app_data = data.get(str(app_id), {})
        if not app_data.get("success"):
            print(f"  [Steam] ⚠️  App {app_id} not found or failed.")
            return []

        screenshots = app_data["data"].get("screenshots", [])
        # `path_full` gives the highest resolution image
        return [s["path_full"] for s in screenshots]

    except Exception as e:
        print(f"  [Steam] ❌ Error fetching app {app_id}: {e}")
        return []


# ── Download a single image ───────────────────────────────────────────────────
def download_image(url: str, save_path: Path) -> bool:
    """Download image from URL and save to disk. Returns True on success."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        img = Image.open(BytesIO(resp.content)).convert("RGB")
        img.save(save_path)
        return True
    except Exception as e:
        print(f"  [Steam] ❌ Failed to download {url}: {e}")
        return False


# ── Main ──────────────────────────────────────────────────────────────────────
def collect_steam_screenshots(cfg: dict) -> pd.DataFrame:
    steam_cfg = cfg["steam"]
    raw_dir   = Path(cfg["paths"]["raw_dir"]) / steam_cfg["output_subdir"]
    max_imgs  = steam_cfg["max_images_per_game"]

    records = []

    for game_entry in tqdm(steam_cfg["game_ids"], desc="Games"):
        app_id     = game_entry["app_id"]
        game_name  = game_entry["name"]
        scene_hint = game_entry.get("scene_hint", "")

        # Create per-game folder (sanitize name for filesystem)
        safe_name = game_name.replace(" ", "_").replace(":", "")
        game_dir  = raw_dir / safe_name
        game_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n[Steam] Fetching screenshots for: {game_name} (appID={app_id})")
        urls = get_steam_screenshots(app_id)
        time.sleep(DELAY_SECONDS)

        if not urls:
            continue

        urls = urls[:max_imgs]
        print(f"  → Found {len(urls)} screenshots, downloading...")

        for i, url in enumerate(tqdm(urls, desc=f"  {game_name}", leave=False)):
            filename  = f"steam_{app_id}_{i:03d}.jpg"
            save_path = game_dir / filename

            if save_path.exists():
                print(f"  [Steam] Skipping (already exists): {filename}")
            else:
                success = download_image(url, save_path)
                if not success:
                    continue
                time.sleep(0.3)  # polite delay between image downloads

            # Load saved image for metadata
            try:
                img = Image.open(save_path)
                w, h = img.size
            except Exception:
                w, h = None, None

            records.append({
                "filepath":   str(save_path),
                "game":       game_name,
                "source":     "steam",
                "scene_type": None,        # to be labeled; use scene_hint as guide
                "scene_hint": scene_hint,
                "width":      w,
                "height":     h,
                "steam_app_id": app_id,
            })

    df = pd.DataFrame(records)
    print(f"\n[Steam] ✅ Collected {len(df)} images across {df['game'].nunique()} games.")
    return df


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    cfg = load_config()
    df  = collect_steam_screenshots(cfg)

    meta_path = Path(cfg["paths"]["metadata_csv"])
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    if meta_path.exists():
        existing = pd.read_csv(meta_path)
        df = pd.concat([existing, df], ignore_index=True)

    df.to_csv(meta_path, index=False)
    print(f"\n[Steam] Metadata saved → {meta_path}")
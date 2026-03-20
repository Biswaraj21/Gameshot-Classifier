"""
src/collect_reddit.py
──────────────────────
Source 3: Scrape gaming screenshots from Reddit using PRAW (free).
Targets r/gaming, r/GameScreenshots, r/IndieGaming, etc.

Setup (one-time, free):
  1. Go to https://www.reddit.com/prefs/apps
  2. Click "create another app" → choose "script"
  3. Fill in any name & redirect URI (http://localhost)
  4. Copy your client_id and client_secret
  5. Set environment variables:
       export REDDIT_CLIENT_ID="your_client_id"
       export REDDIT_CLIENT_SECRET="your_client_secret"
       export REDDIT_USER_AGENT="GameShotClassifier/1.0"

Run:
    python src/collect_reddit.py
"""

import os
import re
import time
import yaml
import praw
import requests
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from PIL import Image
from io import BytesIO


# ── Config ────────────────────────────────────────────────────────────────────
CONFIG_PATH = Path(__file__).parent.parent / "configs" / "data_config.yaml"

HEADERS = {"User-Agent": os.environ.get("REDDIT_USER_AGENT", "GameShotClassifier/1.0")}


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def get_reddit_client() -> praw.Reddit:
    """Create a read-only Reddit client from environment variables."""
    client_id     = os.environ.get("REDDIT_CLIENT_ID")
    client_secret = os.environ.get("REDDIT_CLIENT_SECRET")
    user_agent    = os.environ.get("REDDIT_USER_AGENT", "GameShotClassifier/1.0")

    if not client_id or not client_secret:
        raise EnvironmentError(
            "\n[Reddit] ❌ Missing Reddit API credentials.\n"
            "Please set REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET environment variables.\n"
            "See the module docstring for setup instructions."
        )

    return praw.Reddit(
        client_id=client_id,
        client_secret=client_secret,
        user_agent=user_agent,
        read_only=True,
    )


def is_image_url(url: str, allowed_exts: list[str]) -> bool:
    """Check if URL points to an image file."""
    return any(url.lower().endswith(ext) for ext in allowed_exts)


def download_image(url: str, save_path: Path) -> bool:
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        img = Image.open(BytesIO(resp.content)).convert("RGB")
        img.save(save_path)
        return True
    except Exception as e:
        return False


def extract_game_from_title(title: str) -> str:
    """
    Attempt to extract a game name from a Reddit post title.
    Looks for patterns like [Game Name] or (Game Name).
    Returns raw title if no match found — will be cleaned later.
    """
    bracket_match = re.search(r"\[([^\]]+)\]|\(([^)]+)\)", title)
    if bracket_match:
        return (bracket_match.group(1) or bracket_match.group(2)).strip()
    return "unknown"


# ── Main ──────────────────────────────────────────────────────────────────────
def collect_reddit_screenshots(cfg: dict) -> pd.DataFrame:
    reddit_cfg    = cfg["reddit"]
    raw_dir       = Path(cfg["paths"]["raw_dir"]) / reddit_cfg["output_subdir"]
    allowed_exts  = reddit_cfg["allowed_extensions"]
    min_score     = reddit_cfg["min_score"]
    skipped_flairs = {f.lower() for f in reddit_cfg.get("flairs_to_skip", [])}

    reddit  = get_reddit_client()
    records = []

    for sub_cfg in reddit_cfg["subreddits"]:
        subreddit_name = sub_cfg["name"]
        limit          = sub_cfg["limit"]

        print(f"\n[Reddit] Scraping r/{subreddit_name} (limit={limit}, min_score={min_score})")

        sub_dir = raw_dir / subreddit_name
        sub_dir.mkdir(parents=True, exist_ok=True)

        subreddit = reddit.subreddit(subreddit_name)
        posts     = subreddit.top(time_filter="year", limit=limit)

        collected = 0
        for post in tqdm(posts, desc=f"  r/{subreddit_name}", total=limit):
            # ── Filters ───────────────────────────────────────────────────────
            if post.score < min_score:
                continue
            if post.is_self:           # text-only post
                continue

            # Skip unwanted flairs
            flair = (post.link_flair_text or "").lower()
            if any(skip in flair for skip in skipped_flairs):
                continue

            url = post.url
            if not is_image_url(url, allowed_exts):
                # Handle Reddit gallery or Imgur
                if "reddit.com/gallery" in url or "imgur.com" in url:
                    pass  # Could expand gallery support here
                continue

            # ── Download ──────────────────────────────────────────────────────
            ext      = Path(url).suffix or ".jpg"
            filename = f"reddit_{post.id}{ext}"
            save_path = sub_dir / filename

            if save_path.exists():
                pass  # already downloaded
            else:
                success = download_image(url, save_path)
                if not success:
                    continue
                time.sleep(0.5)

            try:
                img = Image.open(save_path)
                w, h = img.size
            except Exception:
                w, h = None, None

            game_name = extract_game_from_title(post.title)

            records.append({
                "filepath":    str(save_path),
                "game":        game_name,
                "source":      "reddit",
                "subreddit":   subreddit_name,
                "scene_type":  None,
                "post_title":  post.title,
                "post_score":  post.score,
                "post_id":     post.id,
                "width":       w,
                "height":      h,
            })
            collected += 1

        print(f"  → Collected {collected} images from r/{subreddit_name}")

    df = pd.DataFrame(records)
    print(f"\n[Reddit] ✅ Total: {len(df)} images.")
    return df


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    cfg = load_config()

    try:
        df = collect_reddit_screenshots(cfg)
    except EnvironmentError as e:
        print(e)
        raise SystemExit(1)

    meta_path = Path(cfg["paths"]["metadata_csv"])
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    if meta_path.exists():
        existing = pd.read_csv(meta_path)
        df = pd.concat([existing, df], ignore_index=True)

    df.to_csv(meta_path, index=False)
    print(f"\n[Reddit] Metadata saved → {meta_path}")
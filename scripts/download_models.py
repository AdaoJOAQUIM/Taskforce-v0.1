"""Download CPU-optimized models based on config file."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import httpx
import yaml
from loguru import logger


def download_file(url: str, dest_path: str, chunk_size: int = 1024 * 1024) -> None:
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    if os.path.exists(dest_path):
        size_gb = os.path.getsize(dest_path) / 1024**3
        logger.info(f"Already exists: {dest_path} ({size_gb:.2f}GB), skipping")
        return

    logger.info(f"Downloading: {url}")
    with httpx.stream("GET", url, follow_redirects=True, timeout=None) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        downloaded = 0
        with open(dest_path, "wb") as f:
            for chunk in r.iter_bytes(chunk_size):
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded / total * 100
                    print(f"\r  {pct:.1f}% ({downloaded/1024**3:.2f}/{total/1024**3:.2f} GB)", end="")
    print()
    logger.info(f"Downloaded: {dest_path}")


def download_hf_model(hf_id: str, dest_dir: str) -> None:
    try:
        from transformers import AutoTokenizer, AutoModel
        os.makedirs(dest_dir, exist_ok=True)
        logger.info(f"Downloading HF model: {hf_id}")
        AutoTokenizer.from_pretrained(hf_id, cache_dir=dest_dir)
        logger.info(f"Cached: {hf_id}")
    except ImportError:
        logger.warning("transformers not installed, skipping HF download")
    except Exception as e:
        logger.error(f"HF download failed for {hf_id}: {e}")


def main():
    p = argparse.ArgumentParser(description="Download CPU models")
    p.add_argument("--config", default="models/configs/default_models.yaml")
    p.add_argument("--tier", choices=["minimal", "standard", "full"], default="minimal")
    p.add_argument("--weights-dir", default="models/weights")
    args = p.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    weights_dir = args.weights_dir
    tier_models = config.get(args.tier, [])

    logger.info(f"Downloading {len(tier_models)} models ({args.tier} tier)")

    for model in tier_models:
        if "url" in model:
            dest = os.path.join(weights_dir, model["filename"])
            try:
                download_file(model["url"], dest)
            except Exception as e:
                logger.error(f"Failed to download {model['name']}: {e}")
        elif "hf_id" in model:
            hf_dir = os.path.join(weights_dir, "hf_cache")
            download_hf_model(model["hf_id"], hf_dir)

    logger.info("All downloads complete.")


if __name__ == "__main__":
    main()

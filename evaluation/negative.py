#!/usr/bin/env python3
"""Collect and verify the small out-of-scope negative image set for GreenWise.

Every image comes from Wikimedia Commons and carries a public license
(CC0 / CC BY / CC BY-SA) recorded below and in .cache/negative/manifest.json.
The script only downloads, validates and indexes these public files. It never
calls a model, reads keys or touches private files.

Usage:
    python evaluation/negative.py             # download missing images, verify, write CSV
    python evaluation/negative.py --force     # re-download every image
    python evaluation/negative.py --verify    # verify existing images only
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "negative"
CACHE_DIR = ROOT / ".cache" / "negative"
CSV_PATH = DATA_DIR / "sources.csv"
MANIFEST_PATH = CACHE_DIR / "manifest.json"
USER_AGENT = "GreenWiseEval/1.0 (educational project; Wikimedia Commons negative set)"
MIN_SIDE = 200
MIN_BYTES = 5000
EXPECTED_MIN, EXPECTED_MAX = 15, 30

# 24 public Wikimedia Commons images: 6 cats, 6 dogs, 6 household objects,
# 6 non-tomato plants. Titles/keywords were chosen to avoid people and faces.
# "page" is the public source page with author and license details;
# "download" is the 960px thumbnail URL served by Wikimedia Commons.
SOURCES = [
    # --- cats ---
    {
        "path": "data/negative/cat_01.jpg",
        "category": "cat",
        "license": "CC BY-SA 2.5",
        "page": "https://commons.wikimedia.org/wiki/File:Six_weeks_old_cat_(aka).jpg",
        "download": "https://thumb.wikimedia.org/wikipedia/commons/thumb/c/c1/Six_weeks_old_cat_%28aka%29.jpg/960px-Six_weeks_old_cat_%28aka%29.jpg?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=thumbnail",
    },
    {
        "path": "data/negative/cat_02.jpg",
        "category": "cat",
        "license": "CC BY-SA 2.0",
        "page": "https://commons.wikimedia.org/wiki/File:BEN_Bengalian_kitten_(4492540155).jpg",
        "download": "https://thumb.wikimedia.org/wikipedia/commons/thumb/4/40/BEN_Bengalian_kitten_%284492540155%29.jpg/960px-BEN_Bengalian_kitten_%284492540155%29.jpg?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=thumbnail",
    },
    {
        "path": "data/negative/cat_03.jpg",
        "category": "cat",
        "license": "CC BY-SA 4.0",
        "page": "https://commons.wikimedia.org/wiki/File:Oriental_shorthair_kitten.jpg",
        "download": "https://thumb.wikimedia.org/wikipedia/commons/thumb/2/28/Oriental_shorthair_kitten.jpg/960px-Oriental_shorthair_kitten.jpg?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=thumbnail",
    },
    {
        "path": "data/negative/cat_04.jpg",
        "category": "cat",
        "license": "CC BY 4.0",
        "page": "https://commons.wikimedia.org/wiki/File:Black-ticked-tabby-oriental-shorthair-kitten.jpg",
        "download": "https://thumb.wikimedia.org/wikipedia/commons/thumb/1/10/Black-ticked-tabby-oriental-shorthair-kitten.jpg/960px-Black-ticked-tabby-oriental-shorthair-kitten.jpg?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=thumbnail",
    },
    {
        "path": "data/negative/cat_05.jpg",
        "category": "cat",
        "license": "CC BY-SA 3.0",
        "page": "https://commons.wikimedia.org/wiki/File:%E0%B4%AA%E0%B5%82%E0%B4%9A%E0%B5%8D%E0%B4%9A%E0%B4%95%E0%B5%8D%E0%B4%95%E0%B5%81%E0%B4%9E%E0%B5%8D%E0%B4%9E%E0%B5%81%E0%B4%99%E0%B5%8D%E0%B4%99%E0%B5%BE_(17_%E0%B4%A6%E0%B4%BF%E0%B4%B5%E0%B4%B8%E0%B4%82_%E0%B4%AA%E0%B5%8D%E0%B4%B0%E0%B4%BE%E0%B4%AF%E0%B4%82).JPG",
        "download": "https://thumb.wikimedia.org/wikipedia/commons/thumb/c/c9/%E0%B4%AA%E0%B5%82%E0%B4%9A%E0%B5%8D%E0%B4%9A%E0%B4%95%E0%B5%8D%E0%B4%95%E0%B5%81%E0%B4%9E%E0%B5%8D%E0%B4%9E%E0%B5%81%E0%B4%99%E0%B5%8D%E0%B4%99%E0%B5%BE_%2817_%E0%B4%A6%E0%B4%BF%E0%B4%B5%E0%B4%B8%E0%B4%82_%E0%B4%AA%E0%B5%8D%E0%B4%B0%E0%B4%BE%E0%B4%AF%E0%B4%82%29.JPG/960px-%E0%B4%AA%E0%B5%82%E0%B4%9A%E0%B5%8D%E0%B4%9A%E0%B4%95%E0%B5%8D%E0%B4%95%E0%B5%81%E0%B4%9E%E0%B5%8D%E0%B4%9E%E0%B5%81%E0%B4%99%E0%B5%8D%E0%B4%99%E0%B5%BE_%2817_%E0%B4%A6%E0%B4%BF%E0%B4%B5%E0%B4%B8%E0%B4%82_%E0%B4%AA%E0%B5%8D%E0%B4%B0%E0%B4%BE%E0%B4%AF%E0%B4%82%29.JPG?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=thumbnail",
    },
    {
        "path": "data/negative/cat_06.jpg",
        "category": "cat",
        "license": "CC BY-SA 2.0",
        "page": "https://commons.wikimedia.org/wiki/File:1-month-old_kittens_32.jpg",
        "download": "https://thumb.wikimedia.org/wikipedia/commons/thumb/1/1d/1-month-old_kittens_32.jpg/960px-1-month-old_kittens_32.jpg?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=thumbnail",
    },
    # --- dogs ---
    {
        "path": "data/negative/dog_01.jpg",
        "category": "dog",
        "license": "CC BY-SA 4.0",
        "page": "https://commons.wikimedia.org/wiki/File:D%C3%BClmen,_Hausd%C3%BClmen,_Golden_Retriever_--_2022_--_5945.jpg",
        "download": "https://thumb.wikimedia.org/wikipedia/commons/thumb/b/bf/D%C3%BClmen%2C_Hausd%C3%BClmen%2C_Golden_Retriever_--_2022_--_5945.jpg/960px-D%C3%BClmen%2C_Hausd%C3%BClmen%2C_Golden_Retriever_--_2022_--_5945.jpg?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=thumbnail",
    },
    {
        "path": "data/negative/dog_02.jpg",
        "category": "dog",
        "license": "CC BY 3.0",
        "page": "https://commons.wikimedia.org/wiki/File:A_Golden_Retriever-9_(Barras).JPG",
        "download": "https://thumb.wikimedia.org/wikipedia/commons/thumb/7/74/A_Golden_Retriever-9_%28Barras%29.JPG/960px-A_Golden_Retriever-9_%28Barras%29.JPG?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=thumbnail",
    },
    {
        "path": "data/negative/dog_03.jpg",
        "category": "dog",
        "license": "CC BY-SA 4.0",
        "page": "https://commons.wikimedia.org/wiki/File:Golden_Retriever_dog_at_MAV-USP.jpg",
        "download": "https://thumb.wikimedia.org/wikipedia/commons/thumb/7/70/Golden_Retriever_dog_at_MAV-USP.jpg/960px-Golden_Retriever_dog_at_MAV-USP.jpg?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=thumbnail",
    },
    {
        "path": "data/negative/dog_04.jpg",
        "category": "dog",
        "license": "CC BY 3.0",
        "page": "https://commons.wikimedia.org/wiki/File:Callie_the_golden_retriever_puppy.jpg",
        "download": "https://thumb.wikimedia.org/wikipedia/commons/thumb/3/33/Callie_the_golden_retriever_puppy.jpg/960px-Callie_the_golden_retriever_puppy.jpg?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=thumbnail",
    },
    {
        "path": "data/negative/dog_05.jpg",
        "category": "dog",
        "license": "CC BY-SA 3.0",
        "page": "https://commons.wikimedia.org/wiki/File:Golden_Retriever_with_a_stick_(Barras).jpg",
        "download": "https://thumb.wikimedia.org/wikipedia/commons/thumb/1/1c/Golden_Retriever_with_a_stick_%28Barras%29.jpg/960px-Golden_Retriever_with_a_stick_%28Barras%29.jpg?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=thumbnail",
    },
    {
        "path": "data/negative/dog_06.jpg",
        "category": "dog",
        "license": "CC BY-SA 4.0",
        "page": "https://commons.wikimedia.org/wiki/File:White_dog_sleeping_on_the_floor_with_puppies_after_nursing_in_Don_Det_Laos.jpg",
        "download": "https://thumb.wikimedia.org/wikipedia/commons/thumb/9/9d/White_dog_sleeping_on_the_floor_with_puppies_after_nursing_in_Don_Det_Laos.jpg/960px-White_dog_sleeping_on_the_floor_with_puppies_after_nursing_in_Don_Det_Laos.jpg?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=thumbnail",
    },
    # --- household objects ---
    {
        "path": "data/negative/object_01.jpg",
        "category": "object",
        "license": "CC BY-SA 4.0",
        "page": "https://commons.wikimedia.org/wiki/File:Coffee_mug_on_table.jpg",
        "download": "https://thumb.wikimedia.org/wikipedia/commons/thumb/e/eb/Coffee_mug_on_table.jpg/960px-Coffee_mug_on_table.jpg?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=thumbnail",
    },
    {
        "path": "data/negative/object_02.jpg",
        "category": "object",
        "license": "CC BY-SA 3.0",
        "page": "https://commons.wikimedia.org/wiki/File:Coffee_mug_(90973).jpg",
        "download": "https://thumb.wikimedia.org/wikipedia/commons/thumb/b/bf/Coffee_mug_%2890973%29.jpg/960px-Coffee_mug_%2890973%29.jpg?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=thumbnail",
    },
    {
        "path": "data/negative/object_03.jpg",
        "category": "object",
        "license": "CC BY-SA 4.0",
        "page": "https://commons.wikimedia.org/wiki/File:Coffee_mugs.jpg",
        "download": "https://thumb.wikimedia.org/wikipedia/commons/thumb/1/1b/Coffee_mugs.jpg/960px-Coffee_mugs.jpg?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=thumbnail",
    },
    {
        "path": "data/negative/object_04.jpg",
        "category": "object",
        "license": "CC BY-SA 4.0",
        "page": "https://commons.wikimedia.org/wiki/File:A_Ceramic_Vase_in_Kanazawa.jpg",
        "download": "https://thumb.wikimedia.org/wikipedia/commons/thumb/1/1f/A_Ceramic_Vase_in_Kanazawa.jpg/960px-A_Ceramic_Vase_in_Kanazawa.jpg?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=thumbnail",
    },
    {
        "path": "data/negative/object_05.jpg",
        "category": "object",
        "license": "CC BY-SA 4.0",
        "page": "https://commons.wikimedia.org/wiki/File:Lamp_with_a_lampshade_illuminated_by_sunlight.jpg",
        "download": "https://thumb.wikimedia.org/wikipedia/commons/thumb/2/2f/Lamp_with_a_lampshade_illuminated_by_sunlight.jpg/960px-Lamp_with_a_lampshade_illuminated_by_sunlight.jpg?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=thumbnail",
    },
    {
        "path": "data/negative/object_06.jpg",
        "category": "object",
        "license": "CC0",
        "page": "https://commons.wikimedia.org/wiki/File:Wooden_Antique_Table_Lamp.jpg",
        "download": "https://thumb.wikimedia.org/wikipedia/commons/thumb/1/19/Wooden_Antique_Table_Lamp.jpg/960px-Wooden_Antique_Table_Lamp.jpg?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=thumbnail",
    },
    # --- other plants (ferns and succulents, not tomato) ---
    {
        "path": "data/negative/plant_01.jpg",
        "category": "plant",
        "license": "CC0",
        "page": "https://commons.wikimedia.org/wiki/File:Lady_fern_at_Myrstigen_trail_1.jpg",
        "download": "https://thumb.wikimedia.org/wikipedia/commons/thumb/2/24/Lady_fern_at_Myrstigen_trail_1.jpg/960px-Lady_fern_at_Myrstigen_trail_1.jpg?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=thumbnail",
    },
    {
        "path": "data/negative/plant_02.jpg",
        "category": "plant",
        "license": "CC BY-SA 4.0",
        "page": "https://commons.wikimedia.org/wiki/File:Fern_leaf_December.jpg",
        "download": "https://thumb.wikimedia.org/wikipedia/commons/thumb/e/e3/Fern_leaf_December.jpg/960px-Fern_leaf_December.jpg?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=thumbnail",
    },
    {
        "path": "data/negative/plant_03.jpg",
        "category": "plant",
        "license": "CC BY-SA 4.0",
        "page": "https://commons.wikimedia.org/wiki/File:Fern_plant_pic.jpg",
        "download": "https://thumb.wikimedia.org/wikipedia/commons/thumb/a/a3/Fern_plant_pic.jpg/960px-Fern_plant_pic.jpg?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=thumbnail",
    },
    {
        "path": "data/negative/plant_04.jpg",
        "category": "plant",
        "license": "CC BY 4.0",
        "page": "https://commons.wikimedia.org/wiki/File:Fern_leaves_01.jpg",
        "download": "https://thumb.wikimedia.org/wikipedia/commons/thumb/d/de/Fern_leaves_01.jpg/960px-Fern_leaves_01.jpg?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=thumbnail",
    },
    {
        "path": "data/negative/plant_05.jpg",
        "category": "plant",
        "license": "CC BY-SA 4.0",
        "page": "https://commons.wikimedia.org/wiki/File:Succulent_-_Azores.jpg",
        "download": "https://thumb.wikimedia.org/wikipedia/commons/thumb/0/03/Succulent_-_Azores.jpg/960px-Succulent_-_Azores.jpg?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=thumbnail",
    },
    {
        "path": "data/negative/plant_06.jpg",
        "category": "plant",
        "license": "CC BY-SA 4.0",
        "page": "https://commons.wikimedia.org/wiki/File:Close_up_of_succulent_-_3.jpg",
        "download": "https://thumb.wikimedia.org/wikipedia/commons/thumb/6/66/Close_up_of_succulent_-_3.jpg/960px-Close_up_of_succulent_-_3.jpg?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=thumbnail",
    },
]


def fetch(url: str, dest: Path) -> None:
    """Download one public image, preferring curl (works around Python TLS/proxy quirks)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    part.unlink(missing_ok=True)
    curl = shutil.which("curl")
    if curl:
        result = subprocess.run(
            [curl, "-fsSL", "--retry", "2", "--connect-timeout", "15", "-m", "45",
             "-A", USER_AGENT, "-o", str(part), url],
            capture_output=True, text=True,
        )
        if result.returncode == 0 and part.exists() and part.stat().st_size > 0:
            part.replace(dest)
            return
        part.unlink(missing_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=45) as response, open(part, "wb") as handle:
        shutil.copyfileobj(response, handle)
    part.replace(dest)


def inspect_image(path: Path) -> dict:
    from PIL import Image

    size = path.stat().st_size
    if size < MIN_BYTES:
        raise ValueError(f"file too small ({size} bytes)")
    with Image.open(path) as image:
        fmt, (width, height) = image.format, image.size
        image.verify()
    if fmt != "JPEG":
        raise ValueError(f"unexpected format {fmt}")
    if width < MIN_SIDE or height < MIN_SIDE:
        raise ValueError(f"image too small ({width}x{height})")
    with Image.open(path) as image:
        image.load()
        if image.width != width or image.height != height:
            raise ValueError("image size changed while decoding")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"format": fmt, "width": width, "height": height, "bytes": size, "sha256": digest}


def safe_dest(rel_path: str) -> Path:
    dest = (ROOT / rel_path).resolve()
    if DATA_DIR.resolve() not in dest.parents:
        raise ValueError(f"path escapes data/negative: {rel_path}")
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download every image")
    parser.add_argument("--verify", action="store_true", help="only verify existing images")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if not EXPECTED_MIN <= len(SOURCES) <= EXPECTED_MAX:
        print(f"source count {len(SOURCES)} outside {EXPECTED_MIN}-{EXPECTED_MAX}", file=sys.stderr)
        return 1

    manifest = []
    seen_hashes: dict[str, str] = {}
    try:
        for source in SOURCES:
            dest = safe_dest(source["path"])
            if args.verify and not dest.exists():
                raise FileNotFoundError(f"missing image: {source['path']}")
            if args.force or (not dest.exists() and not args.verify):
                staged = CACHE_DIR / dest.name
                print(f"download {source['path']} ...", flush=True)
                fetch(source["download"], staged)
                info = inspect_image(staged)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(staged, dest)
                staged.unlink(missing_ok=True)
            else:
                info = inspect_image(dest)

            digest = info["sha256"]
            if digest in seen_hashes:
                raise ValueError(f"duplicate image: {source['path']} == {seen_hashes[digest]}")
            seen_hashes[digest] = source["path"]

            manifest.append({
                "path": source["path"],
                "category": source["category"],
                "license": source["license"],
                "page": source["page"],
                "download": source["download"],
                **info,
            })
            print(f"ok {source['path']} {info['width']}x{info['height']} {info['bytes']}B {source['license']}")

        categories: dict[str, int] = {}
        for item in manifest:
            categories[item["category"]] = categories.get(item["category"], 0) + 1
        if len(set(categories)) < 4:
            raise ValueError(f"expected 4 categories, got {categories}")

        with open(CSV_PATH, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["path", "category", "url"])
            writer.writeheader()
            for item in manifest:
                writer.writerow({"path": item["path"], "category": item["category"], "url": item["page"]})

        with open(MANIFEST_PATH, "w", encoding="utf-8") as handle:
            json.dump({"source": "Wikimedia Commons", "count": len(manifest),
                       "categories": categories, "images": manifest}, handle, ensure_ascii=False, indent=1)
    except Exception as exc:
        print(f"negative dataset error: {exc}", file=sys.stderr)
        return 1

    print(f"verified {len(manifest)} images: {categories}")
    print(f"csv: {CSV_PATH.relative_to(ROOT)}")
    print(f"manifest: {MANIFEST_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

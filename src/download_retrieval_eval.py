"""Download the image-text retrieval test sets (Karpathy splits) used by the VLM attack.

    uv run python src/download_retrieval_eval.py --dataset flickr30k coco

    flickr30k: Flickr30k 1K test   (1000 images,  5 captions each)
    coco:      MSCOCO 2014 5K test (5000 images, first 5 captions each)
    flickr30k_full: all of Flickr30k, Karpathy split (31014 images: 29000 train / 1014 val / 1000 test)

Each image is resized so its shorter side is 256, then center-cropped to 256x256 (the VAE
attack resolution; CLIP's own preprocessing also center-crops), and saved as a PNG:

    data/<dataset>_test/images/<stem>.png
    data/<dataset>_test/captions.json   [{"image": "<stem>.png", "captions": [5 strings]}, ...]

flickr30k_full is saved to data/flickr30k/ and each entry also has its "split".
"""

import argparse
import csv
import json
import zipfile
from io import BytesIO
from pathlib import Path

from huggingface_hub import hf_hub_download
from PIL import Image
from tqdm import tqdm

import config as cfg

SOURCES = {
    "flickr30k": ("nlphuji/flickr_1k_test_image_text_retrieval", "test_1k_flickr.csv", "images_flickr_1k_test.zip"),
    "coco": ("nlphuji/mscoco_2014_5k_test_image_text_retrieval", "test_5k_mscoco_2014.csv",
             "images_mscoco_2014_5k_test.zip"),
    "flickr30k_full": ("nlphuji/flickr30k", "flickr_annotations_30k.csv", "flickr30k-images.zip"),
}
OUT_DIRS = {"flickr30k_full": cfg.DATA_DIR / "flickr30k"}
CAPTIONS_PER_IMAGE = 5


def center_crop(image: Image.Image, size: int) -> Image.Image:
    width, height = image.size
    scale = size / min(width, height)
    image = image.resize((max(size, round(width * scale)), max(size, round(height * scale))), Image.BICUBIC)
    left, top = (image.width - size) // 2, (image.height - size) // 2
    return image.crop((left, top, left + size, top + size))


def download(name: str, size: int) -> None:
    repo, csv_name, zip_name = SOURCES[name]
    out_dir = OUT_DIRS.get(name) or cfg.retrieval_dir(name)
    image_dir = out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(Path(hf_hub_download(repo, csv_name, repo_type="dataset")).open(encoding="utf-8")))
    archive = zipfile.ZipFile(hf_hub_download(repo, zip_name, repo_type="dataset"))
    # zip members are looked up by file name only; nothing is extracted to disk
    members = {Path(member).name: member for member in archive.namelist() if not member.endswith("/")}

    entries = []
    for row in tqdm(rows, desc=name, unit="image"):
        filename = row["filename"]
        captions = json.loads(row["raw"])[:CAPTIONS_PER_IMAGE]
        if len(captions) != CAPTIONS_PER_IMAGE:
            raise ValueError(f"{filename} has {len(captions)} captions, expected {CAPTIONS_PER_IMAGE}")
        target = image_dir / f"{Path(filename).stem}.png"
        if not target.exists():
            with Image.open(BytesIO(archive.read(members[filename]))) as image:
                center_crop(image.convert("RGB"), size).save(target, format="PNG")
        entry = {"image": target.name, "captions": [c.strip() for c in captions]}
        if "split" in row:
            entry["split"] = row["split"]
        entries.append(entry)
    (out_dir / "captions.json").write_text(json.dumps(entries, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{name}: {len(entries)} images, {len(entries) * CAPTIONS_PER_IMAGE} captions -> {out_dir}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", nargs="+", choices=tuple(SOURCES), default=["flickr30k"])
    p.add_argument("--size", type=int, default=cfg.H)
    args = p.parse_args()
    for name in args.dataset:
        download(name, args.size)


if __name__ == "__main__":
    main()

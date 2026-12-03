"""Resize the raw fastener dataset into data/ (400x400, EXIF stripped, duplicates skipped).

Usage: python prepare_data.py "path/to/Dataset 2_Fastener"
"""
import hashlib
import sys
from pathlib import Path

from PIL import Image, ImageOps

SIZE = (400, 400)
SPLITS = {"Train": "train", "Validiation": "val", "Test": "test"}
CLASSES = {"Defective": "defective", "Non Defective": "non_defective"}

if len(sys.argv) != 2:
    sys.exit(__doc__)

src = Path(sys.argv[1])
dst = Path(__file__).parent / "data"
seen = set()

for src_split, split in SPLITS.items():
    for src_cls, cls in CLASSES.items():
        out_dir = dst / split / cls
        out_dir.mkdir(parents=True, exist_ok=True)
        for path in sorted((src / src_split / src_cls).glob("*.jpg")):
            digest = hashlib.md5(path.read_bytes()).hexdigest()
            if digest in seen:
                print(f"skip duplicate: {path.name}")
                continue
            seen.add(digest)
            with Image.open(path) as img:
                img.draft("RGB", SIZE)  # decode the JPEG at reduced scale, much faster for 4000x3000 photos
                img = ImageOps.exif_transpose(img).convert("RGB").resize(SIZE, Image.Resampling.LANCZOS)
            img.save(out_dir / path.name, quality=95)
        print(f"{split}/{cls}: {len(list(out_dir.glob('*.jpg')))}")

assert all(not Image.open(p).getexif() for p in dst.rglob("*.jpg")), "EXIF (GPS) left in output"
print("done, no EXIF in output")

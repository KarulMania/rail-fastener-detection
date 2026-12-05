"""Build data/ from two sources: 2022 photos for training, the untouched 2020 photos for testing.

Every photo is resized to 400x400 with EXIF (GPS) stripped; exact duplicates are skipped.

Usage: python prepare_data.py <hf defect-detection folder> <kaggle "Railway Track fault Detection Updated" folder>
"""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

SIZE = (400, 400)
DEFECT_BOXES = {"defective fishplate", "missing fastener"}
LABEL_FIXES = {"IMG_20201114_102410.jpg": "defective"}  # missing bolt, labeled non-defective in the Kaggle set

if len(sys.argv) != 3:
    sys.exit(__doc__)

hf, kaggle = map(Path, sys.argv[1:])
dst = Path(__file__).parent / "data"
if dst.exists():
    sys.exit("data/ already exists, delete it first so old files don't mix in")
seen, counts = set(), Counter()


def save(path, split, cls, name):
    digest = hashlib.md5(path.read_bytes()).hexdigest()
    if digest in seen:
        print(f"skip duplicate: {path.name}")
        return
    seen.add(digest)
    with Image.open(path) as img:
        img.draft("RGB", SIZE)  # decode the JPEG at reduced scale, much faster for 4000x3000 photos
        img = ImageOps.exif_transpose(img).convert("RGB").resize(SIZE, Image.Resampling.LANCZOS)
    out_dir = dst / split / cls
    out_dir.mkdir(parents=True, exist_ok=True)
    img.save(out_dir / name, quality=95)
    counts[split, name[4:12], cls] += 1  # name[4:12] is the shooting day, e.g. 20201114


# test: Kaggle phone photos only (IMG_*), the internet images in that set are left out
test_photos = sorted(kaggle.glob("*/*/IMG_*.jpg"))
for path in test_photos:
    cls = LABEL_FIXES.get(path.name, "defective" if path.parent.name == "Defective" else "non_defective")
    save(path, "test", cls, path.name)

# train: a photo is defective if it has at least one defect box
test_names = {p.name for p in test_photos}
for coco in sorted(hf.glob("*/_annotations.coco.json")):
    ann = json.loads(coco.read_text())
    defect_ids = {c["id"] for c in ann["categories"] if c["name"] in DEFECT_BOXES}
    assert len(defect_ids) == len(DEFECT_BOXES), f"defect category names changed in {coco}"
    defective = {a["image_id"] for a in ann["annotations"] if a["category_id"] in defect_ids}
    for im in ann["images"]:
        name = re.sub(r"_jpg\.rf\.\w+\.jpg$", ".jpg", im["file_name"])  # drop the Roboflow suffix
        if name in test_names:  # same photo is in the test set, keep it out of training
            continue
        save(coco.parent / im["file_name"], "train", "defective" if im["id"] in defective else "non_defective", name)

for (split, day, cls), n in sorted(counts.items()):
    print(f"{split:5s} {day} {cls:13s} {n}")
assert all(not Image.open(p).getexif() for p in dst.rglob("*.jpg")), "EXIF (GPS) left in output"
print("done, no EXIF in output")

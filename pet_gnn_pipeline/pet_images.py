"""
Prepare a small, clean, clearly-labelled DEMO set of pet photos from the Oxford-IIIT Pet Dataset
(37 breeds: 25 dog, 12 cat; CC BY-SA 4.0). Use it for testing the website and for a vet to check the labels.

What it does
  1. (optional --download) fetches the dataset from the official Oxford site, or you extract it yourself.
  2. Reads annotations/list.txt and builds a clean label for every image:
       species (Cat / Dog, from list.txt, cross-checked with the file name)
       breed   (from the file name, e.g. "american_pit_bull_terrier_12" -> "American Pit Bull Terrier")
  3. Picks N photos per breed (default 16 -> about 592 pets, fixed seed) and cleans each one:
       - skips unreadable / corrupt files and photos that are too small (under 200 px)
       - converts every image to RGB (a few are greyscale / PNG saved as .jpg)
       - skips exact duplicates
       - resizes so the longest side is at most 1000 px and saves as JPEG
  4. Writes everything into one output folder (default ./demo_pets):
       images/DEMO001.jpg ...        the cleaned photos
       demo_pets.csv                 one row per photo, ready to map onto your pets table (is_demo = True)
       vet_review.html               a gallery the vet can open in a browser (photo + labelled breed)
       vet_review_images.csv         sheet for the vet: is the breed label correct? (Y / N + notes)
       vet_review_breeds.csv         sheet for the vet: breed-level typical size (DRAFT values to confirm)
       cleaning_report.txt           what was checked and what was skipped
       README.txt                    source, license and the attribution text to show on the website

What it does NOT do
  The photos come from a research dataset, not from real adoptable animals. Fields that a photo cannot tell
  (age, sex, temperament, activity level, ...) are left EMPTY on purpose. Nothing is invented. Keep these rows
  marked as demo data and separate from your real listings.

Usage (run in the pipeline folder; needs: pip install pillow)
    python prepare_pet_images.py --download            # download + extract into ./oxford-iiit-pet, then prepare
    python prepare_pet_images.py --root oxford-iiit-pet                 # 16 per breed (~592 pets), vet sees 5 per breed
    python prepare_pet_images.py --per-breed 17 --vet-per-breed 0       # ~629 pets, vet sees every photo
    python prepare_pet_images.py --per-breed 10 --seed 1 --out demo_pets_10
"""
import argparse
import csv
import hashlib
import html
import random
import re
import tarfile
import urllib.request
from pathlib import Path

from PIL import Image

OFFICIAL_PAGE = "https://www.robots.ox.ac.uk/~vgg/data/pets/"
DATA_URLS = [  # official download locations (if these fail, download manually from OFFICIAL_PAGE)
    "https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz",
    "https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz",
]
SOURCE = "Oxford-IIIT Pet Dataset"
LICENSE = "CC BY-SA 4.0"
ATTRIBUTION = ("Photo from the Oxford-IIIT Pet Dataset (Parkhi, Vedaldi, Zisserman & Jawahar, 2012), "
               "CC BY-SA 4.0. Copyright remains with the original photographers.")

# DRAFT breed-level size guesses from general breed knowledge. They are NOT facts about any animal in a photo.
# The vet confirms or corrects them in vet_review_breeds.csv. Your own size categories may differ.
DRAFT_SIZE = {
    "Abyssinian": "Medium", "Bengal": "Medium", "Birman": "Medium", "Bombay": "Medium",
    "British Shorthair": "Medium", "Egyptian Mau": "Medium", "Maine Coon": "Large", "Persian": "Medium",
    "Ragdoll": "Large", "Russian Blue": "Medium", "Siamese": "Medium", "Sphynx": "Medium",
    "American Bulldog": "Large", "American Pit Bull Terrier": "Medium", "Basset Hound": "Medium",
    "Beagle": "Medium", "Boxer": "Large", "Chihuahua": "Small", "English Cocker Spaniel": "Medium",
    "English Setter": "Large", "German Shorthaired": "Large", "Great Pyrenees": "Large", "Havanese": "Small",
    "Japanese Chin": "Small", "Keeshond": "Medium", "Leonberger": "Large", "Miniature Pinscher": "Small",
    "Newfoundland": "Large", "Pomeranian": "Small", "Pug": "Small", "Saint Bernard": "Large",
    "Samoyed": "Large", "Scottish Terrier": "Small", "Shiba Inu": "Medium",
    "Staffordshire Bull Terrier": "Medium", "Wheaten Terrier": "Medium", "Yorkshire Terrier": "Small",
}

PET_COLUMNS = ["pet_id", "pet_name", "pet_type", "pet_breed", "pet_age", "pet_sex", "pet_size",
               "pet_temperament", "photo_file", "source", "license", "attribution", "original_image", "is_demo"]


# ---------------------------------------------------------------------------
# Getting the data
# ---------------------------------------------------------------------------
def download_and_extract(root):
    root.mkdir(parents=True, exist_ok=True)
    for url in DATA_URLS:
        target = root / url.rsplit("/", 1)[-1]
        if not target.exists():
            print(f"Downloading {url} ...")
            try:
                urllib.request.urlretrieve(url, target)
            except Exception as error:
                raise SystemExit(f"Download failed ({error}).\nDownload the dataset manually from {OFFICIAL_PAGE} "
                                 f"and extract images/ and annotations/ into {root}.")
        with tarfile.open(target) as tar:
            try:
                tar.extractall(root, filter="data")
            except TypeError:       # older Python without extraction filters
                tar.extractall(root)
        print(f"Extracted {target.name}")


def parse_list(list_path):
    """list.txt lines look like: Abyssinian_100 1 1 1  (name, class id, species 1=cat 2=dog, breed id)."""
    rows, issues = [], []
    for line in list_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 4:
            issues.append(f"unreadable line in list.txt: {line!r}")
            continue
        name, _class_id, species_id = parts[0], parts[1], parts[2]
        breed = re.sub(r"_\d+$", "", name).replace("_", " ").title()
        by_case = "Cat" if name[0].isupper() else "Dog"       # in this dataset cat file names start with a capital
        species = {"1": "Cat", "2": "Dog"}.get(species_id)
        if species is None:
            species = by_case
            issues.append(f"{name}: species id {species_id!r} not 1/2, used file-name case ({by_case})")
        elif species != by_case:
            issues.append(f"{name}: list.txt says {species} but file name suggests {by_case} (kept list.txt)")
        rows.append({"name": name, "species": species, "breed": breed})
    # One species per breed: use the majority, so one odd line cannot create a phantom "Dog Egyptian Mau" group.
    counts = {}
    for r in rows:
        counts.setdefault(r["breed"], {}).setdefault(r["species"], 0)
        counts[r["breed"]][r["species"]] += 1
    for r in rows:
        majority = max(counts[r["breed"]], key=counts[r["breed"]].get)
        if r["species"] != majority:
            issues.append(f"{r['name']}: species {r['species']} differs from the majority for {r['breed']} ({majority}); used {majority}")
            r["species"] = majority
    return rows, issues


# ---------------------------------------------------------------------------
# Cleaning one image
# ---------------------------------------------------------------------------
def process_image(src, dst, max_side, min_side):
    """Returns (ok, reason, fingerprint). Writes a cleaned RGB JPEG to dst when ok."""
    try:
        with Image.open(src) as im:
            im.load()
            if min(im.size) < min_side:
                return False, f"too small ({im.size[0]}x{im.size[1]})", None
            note = ""
            if im.mode != "RGB":
                note = f"converted from {im.mode}"
                im = im.convert("RGB")
            im.thumbnail((max_side, max_side))
            fingerprint = hashlib.md5(im.resize((16, 16)).tobytes()).hexdigest()
            dst.parent.mkdir(parents=True, exist_ok=True)
            im.save(dst, "JPEG", quality=90)
            return True, note, fingerprint
    except Exception as error:        # corrupt, truncated, not an image ...
        return False, f"unreadable ({type(error).__name__})", None


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------
def write_csv(path, columns, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in columns})


def write_gallery(path, pets):
    parts = ["<!doctype html><html><head><meta charset='utf-8'><title>Vet review - demo pet photos</title>",
             "<style>body{font-family:sans-serif;margin:24px}h2{margin-top:32px;border-bottom:1px solid #ccc}"
             ".grid{display:flex;flex-wrap:wrap;gap:12px}.card{width:200px;font-size:13px}"
             ".card img{width:200px;height:200px;object-fit:cover;border:1px solid #bbb}</style></head><body>",
             "<h1>Demo pet photos - label check</h1>",
             "<p>For each photo, check that the <b>labelled breed</b> is correct. Record your answer in "
             "<code>vet_review_images.csv</code> (column <code>vet_label_correct</code>: Y or N) and, if N, the correct breed. "
             "Draft breed sizes are in <code>vet_review_breeds.csv</code>.</p>"]
    breed = None
    for pet in pets:
        if pet["pet_breed"] != breed:
            if breed is not None:
                parts.append("</div>")
            breed = pet["pet_breed"]
            parts.append(f"<h2>{html.escape(pet['pet_type'])}: {html.escape(breed)}</h2><div class='grid'>")
        parts.append(f"<div class='card'><img src='{html.escape(pet['photo_file'])}' loading='lazy'>"
                     f"<div><b>{html.escape(pet['pet_id'])}</b><br>Labelled: {html.escape(pet['pet_breed'])}</div></div>")
    parts.append("</div></body></html>")
    path.write_text("\n".join(parts), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="oxford-iiit-pet", help="folder holding images/ and annotations/")
    parser.add_argument("--download", action="store_true", help="download and extract the dataset into --root first")
    parser.add_argument("--per-breed", type=int, default=16,
                        help="photos kept per breed (16 -> about 592 pets across the 37 breeds)")
    parser.add_argument("--vet-per-breed", type=int, default=5,
                        help="photos per breed shown to the vet (a random sample of the kept photos; 0 = all of them)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="demo_pets")
    parser.add_argument("--max-side", type=int, default=1000)
    parser.add_argument("--min-side", type=int, default=200)
    args = parser.parse_args()

    root, out = Path(args.root), Path(args.out)
    if args.download:
        download_and_extract(root)
    list_path = root / "annotations" / "list.txt"
    if not list_path.exists() or not (root / "images").exists():
        raise SystemExit(f"Could not find {list_path} and {root / 'images'}.\n"
                         f"Run with --download, or download the dataset from {OFFICIAL_PAGE} and extract it into {root}.")

    entries, issues = parse_list(list_path)
    by_breed = {}
    for e in entries:
        by_breed.setdefault((e["species"], e["breed"]), []).append(e)

    rng = random.Random(args.seed)
    rejected, converted, seen, pets = [], 0, set(), []
    counter = 0
    for (species, breed), items in sorted(by_breed.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        items = sorted(items, key=lambda e: e["name"])
        rng.shuffle(items)
        taken = 0
        for e in items:
            if taken >= args.per_breed:
                break
            src = root / "images" / f"{e['name']}.jpg"
            if not src.exists():
                rejected.append((e["name"], "file missing"))
                continue
            pet_id = f"DEMO{counter + 1:03d}"
            dst = out / "images" / f"{pet_id}.jpg"
            ok, reason, fingerprint = process_image(src, dst, args.max_side, args.min_side)
            if not ok:
                rejected.append((e["name"], reason))
                continue
            if fingerprint in seen:
                dst.unlink(missing_ok=True)
                rejected.append((e["name"], "duplicate of an earlier photo"))
                continue
            seen.add(fingerprint)
            if reason.startswith("converted"):
                converted += 1
            counter += 1
            taken += 1
            pets.append({"pet_id": pet_id, "pet_name": "Demo pet", "pet_type": species, "pet_breed": breed,
                         "photo_file": f"images/{pet_id}.jpg", "source": SOURCE, "license": LICENSE,
                         "attribution": ATTRIBUTION, "original_image": f"{e['name']}.jpg", "is_demo": "True"})
        if taken < args.per_breed:
            issues.append(f"{breed}: only {taken} usable photos (asked for {args.per_breed})")

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "demo_pets.csv", PET_COLUMNS, pets)
    # The vet checks a random sample (the photos were already shuffled per breed, so the first N are a random pick).
    shown, vet_pets = {}, []
    for p in pets:
        shown[p["pet_breed"]] = shown.get(p["pet_breed"], 0) + 1
        if args.vet_per_breed <= 0 or shown[p["pet_breed"]] <= args.vet_per_breed:
            vet_pets.append(p)
    write_gallery(out / "vet_review.html", vet_pets)
    write_csv(out / "vet_review_images.csv",
              ["pet_id", "photo_file", "pet_type", "pet_breed", "vet_label_correct", "vet_correct_breed_if_N", "vet_notes"],
              [{**p, "vet_label_correct": "", "vet_correct_breed_if_N": "", "vet_notes": ""} for p in vet_pets])
    breed_rows = []
    for (species, breed), items in sorted(by_breed.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        n = sum(1 for p in pets if p["pet_breed"] == breed)
        breed_rows.append({"pet_type": species, "pet_breed": breed, "photos_in_sample": n,
                           "draft_size_to_confirm": DRAFT_SIZE.get(breed, ""), "vet_size": "", "vet_notes": ""})
    write_csv(out / "vet_review_breeds.csv",
              ["pet_type", "pet_breed", "photos_in_sample", "draft_size_to_confirm", "vet_size", "vet_notes"], breed_rows)

    report = [
        "CLEANING REPORT", "=" * 60,
        f"Source: {SOURCE} ({LICENSE})",
        f"Images listed in list.txt: {len(entries)} across {len(by_breed)} breeds",
        f"Photos kept: {len(pets)} ({args.per_breed} per breed requested, seed {args.seed})",
        f"Photos in the vet review sample: {len(vet_pets)} ({'all' if args.vet_per_breed <= 0 else str(args.vet_per_breed) + ' per breed, random'})",
        f"Converted to RGB: {converted}",
        f"Skipped while picking: {len(rejected)}",
    ]
    report += [f"  - {n}: {why}" for n, why in rejected]
    report += ["", f"Label checks / notes: {len(issues)}"] + [f"  - {i}" for i in issues]
    report += ["", "Checks done: file exists and opens, minimum size, RGB conversion, exact-duplicate check, "
                   "species cross-check (list.txt vs file name), breed name from file name (title case).",
               "NOT checked: whether the breed label itself is correct. That is what the vet review is for."]
    (out / "cleaning_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    (out / "README.txt").write_text(
        f"Demo pet photos\n===============\nSource: {SOURCE} - {OFFICIAL_PAGE}\nLicense: {LICENSE}\n"
        f"Attribution text to show on the website:\n  {ATTRIBUTION}\n\n"
        "These are demo / test records, not adoptable animals. Keep is_demo = True and do not mix them into real listings.\n"
        "Fields a photo cannot tell (age, sex, temperament, size, ...) are empty on purpose.\n", encoding="utf-8")

    print("\n".join(report[:6]))
    print(f"\nSaved to {out}/ : demo_pets.csv, images/, vet_review.html, vet_review_images.csv, "
          f"vet_review_breeds.csv, cleaning_report.txt, README.txt")


if __name__ == "__main__":
    main()
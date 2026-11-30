"""
Fill in the other pet details (age, sex, size, temperament, activity level, ...) for the DEMO pets made by
prepare_pet_images.py, so they can be loaded into the database and used to test the website.

HOW THE VALUES ARE MADE (nothing here is real information about the animals in the photos)
  - The allowed values and the typical combinations come from YOUR OWN data (data/providers_pets_clean.csv), so
    every demo value is one your system already uses (same labels, same 1-5 scales).
  - For each demo pet, one pet of the same species (and the same breed, if your data has at least 3 of that
    breed) is picked at random from your data, and its attribute block is copied TOGETHER (age, sex, temperament,
    activity level, exercise, housing, ...). Copying the block, instead of drawing each field separately, keeps
    fields consistent with each other, for example a "calm" pet is not given a high activity level.
  - 1-5 ratings are nudged by +-1 for about 15% of values so the demo pets are not exact clones.
  - Size: for breeds that are not in your data, size comes from the breed-level size in
    vet_review_breeds.csv (the vet's `vet_size` if filled in, otherwise the draft), mapped to your size labels.
  - Never copied from the source rows: IDs, pet names, free-text care instructions and photo links.
    Names come from a small list of common pet names.

EVERY output row is flagged is_demo = True and data_origin = demo_synthetic. These are TEST records, not real
adoptable animals, and only the breed labels / breed-level sizes can be reviewed by a vet. Keep them separate
from real listings, and do not describe them as real or validated data in the paper.

Run from the pipeline folder after prepare_pet_images.py:
    python augment_demo_pets.py
    python augment_demo_pets.py --demo demo_pets --source data/providers_pets_clean.csv --seed 7
Output: demo_pets/demo_pets_augmented.csv and demo_pets/augment_report.txt
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

NAMES = [
    "Choco", "Mocha", "Luna", "Max", "Bella", "Coco", "Buddy", "Daisy", "Charlie", "Milo", "Lucky", "Princess",
    "Brownie", "Snowy", "Peanut", "Oreo", "Bruno", "Cookie", "Shadow", "Simba", "Nala", "Leo", "Ginger", "Tofu",
    "Biscuit", "Pepper", "Bantay", "Mingming", "Kiko", "Mara", "Rocky", "Teddy", "Honey", "Cleo", "Zeus", "Pogi",
    "Mimi", "Hachi", "Taro", "Bonbon", "Nico", "Lola", "Oscar", "Ruby", "Sasha", "Toby", "Waffles", "Yuki",
    "Chloe", "Duke", "Gizmo", "Harley", "Jasper", "Kobe", "Lily", "Maya", "Noodles", "Olive", "Pancake", "Ronnie",
]

# Attributes copied together from one source pet (only the ones your file really has are used)
COPY_COLS = [
    "provider_type", "area", "pet_age", "pet_sex", "pet_size", "pet_temperament", "friendly_with_children",
    "interaction_other_animals", "pet_activity_level", "outdoor_frequency", "grooming_frequency_dup",
    "alone_tolerance", "feeding_care", "home_grooming", "petshop_visit", "exercise", "housing", "air_conditioned",
]
RATING_COLS = ["interaction_other_animals", "pet_activity_level", "grooming_frequency_dup", "alone_tolerance",
               "feeding_care", "home_grooming", "petshop_visit"]
NEVER_COPIED = ["pet_id", "provider_id", "pet_name", "care_instructions", "photo_urls"]
JITTER = 0.15
MIN_BREED_ROWS = 3


def label_for(word, labels):
    """Maps a size word (Small / Medium / Large) onto the labels your data uses, e.g. 'Small (up to 10 kg)'."""
    word = str(word or "").strip().lower()
    if not word:
        return None
    hits = [v for v in labels if word in str(v).lower()]
    return min(hits, key=lambda v: len(str(v))) if hits else None


def species_label(want, labels):
    for v in labels:
        if str(v).strip().lower() == want.lower():
            return v
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", default="demo_pets", help="folder made by prepare_pet_images.py")
    parser.add_argument("--source", default="data/providers_pets_clean.csv", help="your cleaned pets file")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    demo_dir = Path(args.demo)
    src = pd.read_csv(args.source)
    demo = pd.read_csv(demo_dir / "demo_pets.csv", keep_default_na=False)
    rng = np.random.RandomState(args.seed)
    notes = []

    # breed-level size: the vet's answer if filled in, else the draft
    breed_size = {}
    breeds_csv = demo_dir / "vet_review_breeds.csv"
    if breeds_csv.exists():
        for _, r in pd.read_csv(breeds_csv, keep_default_na=False).iterrows():
            breed_size[str(r["pet_breed"]).lower()] = str(r["vet_size"]).strip() or str(r["draft_size_to_confirm"]).strip()
    size_labels = src["pet_size"].dropna().unique().tolist() if "pet_size" in src else []

    copy_cols = [c for c in COPY_COLS if c in src.columns]
    missing_cols = [c for c in COPY_COLS if c not in src.columns]
    if missing_cols:
        notes.append(f"Columns not in your file (left out): {missing_cols}")
    rating_cols = [c for c in RATING_COLS if c in src.columns]
    rating_range = {c: (int(np.nanmin(pd.to_numeric(src[c], errors='coerce'))),
                        int(np.nanmax(pd.to_numeric(src[c], errors='coerce')))) for c in rating_cols}

    out_cols = list(src.columns) + ["photo_file", "source", "license", "attribution", "original_image",
                                     "is_demo", "data_origin"]
    pool_by_type = {}
    rows, species_level_breeds = [], set()
    for i, d in enumerate(demo.to_dict("records")):
        label = species_label(d["pet_type"], src["pet_type"].dropna().unique())
        if label is None:
            notes.append(f"{d['pet_id']}: pet_type {d['pet_type']!r} is not a value in your data; row skipped")
            continue
        if label not in pool_by_type:
            pool_by_type[label] = src[src["pet_type"] == label]
        pool = pool_by_type[label]
        same_breed = pool[pool["pet_breed"].astype(str).str.lower() == str(d["pet_breed"]).lower()]
        from_breed = len(same_breed) >= MIN_BREED_ROWS
        template = (same_breed if from_breed else pool).iloc[rng.randint(0, len(same_breed if from_breed else pool))]

        row = {c: "" for c in out_cols}
        for c in copy_cols:
            row[c] = template[c]
        for c in rating_cols:
            value = pd.to_numeric(template[c], errors="coerce")
            value = 3 if pd.isna(value) else int(round(value))
            if rng.rand() < JITTER:
                value += rng.choice([-1, 1])
            lo, hi = rating_range[c]
            row[c] = int(min(max(value, lo), hi))
        if not from_breed:
            species_level_breeds.add((label, d["pet_breed"]))
            mapped = label_for(breed_size.get(str(d["pet_breed"]).lower()), size_labels)
            if mapped is not None:
                row["pet_size"] = mapped
            elif "pet_size" in copy_cols:
                notes.append(f"{d['pet_breed']}: no matching size label, kept the copied size")
        row.update({
            "pet_id": d["pet_id"], "provider_id": "DEMOR" + d["pet_id"].replace("DEMO", ""),
            "pet_name": NAMES[rng.randint(0, len(NAMES))], "pet_type": label, "pet_breed": d["pet_breed"],
            "care_instructions": "", "photo_urls": "", "photo_file": d["photo_file"], "source": d["source"],
            "license": d["license"], "attribution": d["attribution"], "original_image": d["original_image"],
            "is_demo": "True", "data_origin": "demo_synthetic",
        })
        rows.append(row)

    out = pd.DataFrame(rows, columns=out_cols)
    out.to_csv(demo_dir / "demo_pets_augmented.csv", index=False)

    # ---- alignment checks against your own data ----
    report = ["AUGMENT REPORT", "=" * 60,
              f"Demo pets written: {len(out)} (source file: {args.source}, {len(src)} rows, seed {args.seed})",
              "", "Counts by species:"]
    report += [f"  {k}: {v}" for k, v in out["pet_type"].value_counts().items()]
    report += ["", "Alignment checks (every demo value must already exist in your data):"]
    problems = 0
    for c in copy_cols:
        if c in rating_cols:
            lo, hi = rating_range[c]
            bad = out[(out[c] < lo) | (out[c] > hi)]
            ok = bad.empty
            detail = f"within {lo}-{hi}"
        else:
            extra = set(out[c].dropna().astype(str)) - set(src[c].dropna().astype(str))
            ok, detail = not extra, f"unknown values: {sorted(extra)}" if extra else "all values exist in your data"
        problems += 0 if ok else 1
        report.append(f"  {'OK ' if ok else 'BAD'} {c}: {detail}")
    empties = out[copy_cols + ['pet_id', 'pet_name', 'pet_type', 'pet_breed']].isna().sum().sum()
    report.append(f"  {'OK ' if empties == 0 else 'BAD'} missing values in the filled columns: {empties}")
    report.append(f"  {'OK ' if out['pet_id'].is_unique else 'BAD'} pet_id is unique")
    report += ["", f"Breeds not found (3+ times) in your data, so their values are generic for the species "
                   f"({len(species_level_breeds)}):"]
    report += [f"  {sp}: {br}" for sp, br in sorted(species_level_breeds)]
    if "pet_size" in out:
        report += ["", "Demo pet_size counts:"] + [f"  {k}: {v}" for k, v in out["pet_size"].value_counts().items()]
    report += ["", "Notes:"] + ([f"  - {n}" for n in notes] or ["  (none)"])
    report += ["", "All rows are flagged is_demo = True / data_origin = demo_synthetic. Values are generated, not observed."]
    (demo_dir / "augment_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report[:12]))
    print(f"\n... full report: {demo_dir / 'augment_report.txt'}")
    print(f"Saved {demo_dir / 'demo_pets_augmented.csv'}" + (f"  ({problems} alignment problem(s), see the report)" if problems else ""))


if __name__ == "__main__":
    main()
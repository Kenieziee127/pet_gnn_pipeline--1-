"""
Revises demo_pets/demo_pets_augmented.csv following the panel's clarifications and recommendations.
Your original file is never changed; everything goes to new files in the same folder:

    demo_pets_revised.csv        the revised data (same 592 pets, same photos)
    revision_changes.csv         EVERY value that was changed: pet, column, old value, new value, reason
    breed_size_reference.csv     the size class of every breed and where it comes from (check this one)
    data_dictionary.csv          what each column means after the clarifications (for the paper / panel)

What it does
  1. Pet-type -> Species. Column renamed to `species` with the values "Feline (Cat)" / "Canine (Dog)".
     `species_code` (Cat / Dog) is kept next to it, because the database and the website use those two words.
  2. Pet-size is now OBJECTIVE and comes from the BREED, not from the individual animal. Classes: Toy, Small, Medium,
     Medium-Large, Large, Giant (dogs, from your dog size chart) and Small, Medium, Large (cats, from your cat chart).
     Age, sex, lifestyle and body condition no longer change the label (a German Shepherd puppy is still "Large").
     Breeds that are not on your charts are classified from their typical adult weight and marked "verify".
     The old label is kept in `pet_size_original`; `pet_size_model` is the matching label of the OLD 4-size scale
     that the already-trained recommender understands (see the note in the data dictionary).
  3. Temperament: "Low daily energy" now says it is calm and relaxed, not lethargic.
  4. Outdoor activity vs housing: rows that said "None (indoor only)" but live in an Outdoor / Both home are fixed.
  5. Exercise: never more than 2 hours, and kept within a range that fits the breed's energy level.
  6. Near-identical pets: names made unique within a breed, and pets that were identical in every attribute are
     made different (re-drawing a few non-size, non-age answers). Turn off with --keep-duplicates.

Usage (Command Prompt, in the folder that contains demo_pets/):
    python revise_demo_pets.py
"""
import argparse
import csv
import random
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# 1. Species
# ---------------------------------------------------------------------------
SPECIES_LABEL = {"Cat": "Feline (Cat)", "Dog": "Canine (Dog)"}

# ---------------------------------------------------------------------------
# 2. Size classes by breed
# ---------------------------------------------------------------------------
CHART = "From your breed size chart"
ESTIMATED = "Estimated from typical adult weight - please verify"

# Dog weight classes from your "Ultimate Dog Breed Size Ranking" chart. A class is picked by the middle of a breed's
# typical adult weight range; a tie goes to the larger class.
DOG_CLASS_WEIGHT = {
    "Toy": "under 10 lbs", "Small": "10-25 lbs", "Medium": "25-45 lbs",
    "Medium-Large": "45-60 lbs", "Large": "60-100 lbs", "Giant": "over 100 lbs",
}
DOG_UPPER_BOUNDS = [(10, "Toy"), (25, "Small"), (45, "Medium"), (60, "Medium-Large"), (100, "Large")]


def dog_class_for_weight(pounds):
    return next((name for bound, name in DOG_UPPER_BOUNDS if pounds < bound), "Giant")


# breed in the CSV -> (class, the name used on the chart)
DOGS_ON_CHART = {
    "Beagle": ("Medium", "Beagle"),
    "Basset Hound": ("Medium", "Basset Hound"),
    "Staffordshire Bull Terrier": ("Medium", "Staffordshire Bull Terrier"),
    "English Cocker Spaniel": ("Medium", "Cocker Spaniel"),
    "Boxer": ("Medium-Large", "Boxer"),
    "German Shorthaired": ("Medium-Large", "German Shorthaired Pointer"),
    "Havanese": ("Small", "Havanese"),
    "Pug": ("Small", "Pug"),
    "Shiba Inu": ("Small", "Shiba Inu"),
    "Chihuahua": ("Toy", "Chihuahua"),
    "Pomeranian": ("Toy", "Pomeranian"),
    "Yorkshire Terrier": ("Toy", "Yorkshire Terrier"),
    "Saint Bernard": ("Giant", "Saint Bernard"),
}
# breeds that are NOT on the chart: typical adult weight range in lbs (general breed-standard figures)
DOGS_ESTIMATED = {
    "American Bulldog": (60, 120), "American Pit Bull Terrier": (30, 65), "English Setter": (45, 80),
    "Great Pyrenees": (85, 115), "Japanese Chin": (4, 9), "Keeshond": (35, 45), "Leonberger": (90, 170),
    "Miniature Pinscher": (8, 10), "Newfoundland": (100, 150), "Samoyed": (35, 65),
    "Scottish Terrier": (18, 22), "Wheaten Terrier": (30, 40),
}
# cats: your chart only has Large / Medium / Small (+ Sphynx as "hairless / unique, not size-based")
CATS_ON_CHART = {
    "Maine Coon": "Large", "Ragdoll": "Large",
    "British Shorthair": "Medium", "Siamese": "Medium", "Russian Blue": "Medium", "Bengal": "Medium", "Persian": "Medium",
}
CATS_ESTIMATED = {
    "Abyssinian": ("Medium", "typical adult weight about 6-10 lbs, like the chart's Medium breeds"),
    "Birman": ("Medium", "typical adult weight about 6-15 lbs, similar to British Shorthair"),
    "Bombay": ("Medium", "typical adult weight about 6-11 lbs, like the chart's Medium breeds"),
    "Egyptian Mau": ("Medium", "typical adult weight about 6-14 lbs, like the chart's Medium breeds"),
    "Sphynx": ("Medium", "your chart lists Sphynx as hairless/unique and NOT size-based; Medium by typical adult "
                         "weight (about 6-12 lbs)"),
}

# The already-trained recommender knows 4 sizes. This is the closest old label for each new class (a temporary bridge:
# the proper fix is to retrain the model on the new scale).
MODEL_SIZE = {
    "Toy": "Tiny pet-size (20cm)",
    "Small": "Lap pet-size (20cm - 35.5cm)",
    "Medium": "Average pet-size (35.5cm - 61cm)",
    "Medium-Large": "Average pet-size (35.5cm - 61cm)",
    "Large": "Big pet-size (61cm and above)",
    "Giant": "Big pet-size (61cm and above)",
}

# ---------------------------------------------------------------------------
# 5. Exercise by breed energy level (a general-profile estimate: edit if you disagree)
# ---------------------------------------------------------------------------
EXERCISE = ["Less than 30 mins", "30 minutes to 1 hour", "1 - 2 hours"]  # in order; never more than 2 hours
TIER_ALLOWED = {"low": EXERCISE[0:2], "medium": EXERCISE[1:3], "high": EXERCISE[2:3]}
ENERGY_TIER = {
    ("Dog", "Pug"): "low", ("Dog", "Japanese Chin"): "low", ("Dog", "Basset Hound"): "low",
    ("Dog", "Saint Bernard"): "low", ("Dog", "Newfoundland"): "low", ("Dog", "Great Pyrenees"): "low",
    ("Dog", "Chihuahua"): "low",
    ("Dog", "Keeshond"): "medium", ("Dog", "Scottish Terrier"): "medium", ("Dog", "Yorkshire Terrier"): "medium",
    ("Dog", "Pomeranian"): "medium", ("Dog", "Havanese"): "medium", ("Dog", "Leonberger"): "medium",
    ("Dog", "American Bulldog"): "medium", ("Dog", "English Cocker Spaniel"): "medium",
    ("Dog", "Shiba Inu"): "medium", ("Dog", "Staffordshire Bull Terrier"): "medium",
    ("Dog", "Boxer"): "high", ("Dog", "English Setter"): "high", ("Dog", "German Shorthaired"): "high",
    ("Dog", "Beagle"): "high", ("Dog", "Samoyed"): "high", ("Dog", "American Pit Bull Terrier"): "high",
    ("Dog", "Miniature Pinscher"): "high", ("Dog", "Wheaten Terrier"): "high",
    ("Cat", "Persian"): "low", ("Cat", "British Shorthair"): "low", ("Cat", "Ragdoll"): "low",
    ("Cat", "Birman"): "low", ("Cat", "Russian Blue"): "low",
    ("Cat", "Maine Coon"): "medium", ("Cat", "Bombay"): "medium",
    ("Cat", "Abyssinian"): "high", ("Cat", "Bengal"): "high", ("Cat", "Egyptian Mau"): "high",
    ("Cat", "Siamese"): "high", ("Cat", "Sphynx"): "high",
}

OLD_LOW_ENERGY = "Low daily energy; content with minimal playtime"
NEW_LOW_ENERGY = OLD_LOW_ENERGY + " (calm and relaxed, not lethargic)"
NO_OUTDOOR = "None (Indoor activity/exercise only)"
OUTDOOR_HOUSINGS = ("Outdoor (House with open space)", "Both")

# columns that make two pets "the same pet" when everything else matches
NOT_ATTRIBUTES = {"pet_id", "provider_id", "area", "pet_name", "photo_urls", "photo_file", "original_image",
                  "care_instructions", "provider_type", "attribution", "license", "source", "is_demo", "data_origin"}
REDRAW_COLUMNS = ["pet_temperament", "pet_activity_level", "alone_tolerance", "feeding_care",
                  "interaction_other_animals", "home_grooming", "petshop_visit", "grooming_frequency_dup",
                  "friendly_with_children", "air_conditioned"]


def size_for(species_code, breed):
    """(class, basis, detail) for one breed."""
    if species_code == "Dog":
        if breed in DOGS_ON_CHART:
            size, chart_name = DOGS_ON_CHART[breed]
            return size, CHART, f'chart breed "{chart_name}" ({DOG_CLASS_WEIGHT[size]})'
        low, high = DOGS_ESTIMATED[breed]
        size = dog_class_for_weight((low + high) / 2)
        return size, ESTIMATED, f"typical adult weight about {low}-{high} lbs -> {size} ({DOG_CLASS_WEIGHT[size]})"
    if breed in CATS_ON_CHART:
        return CATS_ON_CHART[breed], CHART, f'chart breed "{breed}"'
    size, detail = CATS_ESTIMATED[breed]
    return size, ESTIMATED, detail


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", default="demo_pets", help="folder with demo_pets_augmented.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep-duplicates", action="store_true", help="do not touch near-identical pets")
    args = parser.parse_args()

    demo = Path(args.demo)
    source = demo / "demo_pets_augmented.csv"
    encoding = "utf-8-sig" if source.read_bytes()[:3] == b"\xef\xbb\xbf" else "utf-8"
    df = pd.read_csv(source, dtype=str, keep_default_na=False, encoding=encoding)
    rng = random.Random(args.seed)
    changes = []

    def change(pet_id, column, old, new, reason):
        if old != new:
            changes.append({"pet_id": pet_id, "column": column, "old_value": old, "new_value": new, "reason": reason})

    # ---- 1. species -------------------------------------------------------------
    df["species_code"] = df["pet_type"]
    df["species"] = df["pet_type"].map(SPECIES_LABEL)
    if df["species"].isna().any():
        raise SystemExit(f"Unexpected pet_type values: {sorted(df.loc[df['species'].isna(), 'pet_type'].unique())}")
    for pet_id, old, new in zip(df["pet_id"], df["pet_type"], df["species"]):
        change(pet_id, "pet_type -> species", old, new, "Panel: rename Pet-type to Species (Feline (Cat), Canine (Dog))")

    # ---- 2. objective size by breed ---------------------------------------------
    df["pet_size_original"] = df["pet_size"]
    info = {key: size_for(*key) for key in df[["species_code", "pet_breed"]].drop_duplicates().itertuples(index=False)}
    df["pet_size"] = [info[(s, b)][0] for s, b in zip(df["species_code"], df["pet_breed"])]
    df["pet_size_basis"] = [info[(s, b)][1] for s, b in zip(df["species_code"], df["pet_breed"])]
    df["pet_size_note"] = [info[(s, b)][2] for s, b in zip(df["species_code"], df["pet_breed"])]
    df["pet_size_model"] = df["pet_size"].map(MODEL_SIZE)
    for pet_id, old, new, breed in zip(df["pet_id"], df["pet_size_original"], df["pet_size"], df["pet_breed"]):
        change(pet_id, "pet_size", old, new,
               f"Panel: label size objectively. Size of the breed ({breed}), not of the individual pet")

    # ---- 3. temperament wording ---------------------------------------------------
    for i in df.index[df["pet_temperament"] == OLD_LOW_ENERGY]:
        df.at[i, "pet_temperament"] = NEW_LOW_ENERGY
        change(df.at[i, "pet_id"], "pet_temperament", OLD_LOW_ENERGY, NEW_LOW_ENERGY,
               'Panel: "low daily energy" can be read as lethargic')

    # ---- 4. outdoor activity must agree with housing -------------------------------
    for housing in OUTDOOR_HOUSINGS:
        same_housing = df["housing"] == housing
        pool = df.loc[same_housing & (df["outdoor_frequency"] != NO_OUTDOOR), "outdoor_frequency"].tolist()
        for i in df.index[same_housing & (df["outdoor_frequency"] == NO_OUTDOOR)]:
            new = rng.choice(pool)
            change(df.at[i, "pet_id"], "outdoor_frequency", NO_OUTDOOR, new,
                   f'Panel: contradicts housing "{housing}" (re-drawn from the other answers of the same housing type)')
            df.at[i, "outdoor_frequency"] = new

    # ---- 5. exercise: at most 2 hours, and suited to the breed -----------------------
    for i in df.index:
        pet_id, key = df.at[i, "pet_id"], (df.at[i, "species_code"], df.at[i, "pet_breed"])
        old = df.at[i, "exercise"]
        value = "1 - 2 hours" if old == "More than 2 hours" else old
        reasons = ["Panel: exercise should not be more than 2 hours"] if value != old else []
        tier = ENERGY_TIER[key]
        if value not in TIER_ALLOWED[tier]:
            here = EXERCISE.index(value)
            value = min(TIER_ALLOWED[tier], key=lambda option: (abs(EXERCISE.index(option) - here), -EXERCISE.index(option)))
            reasons.append(f"Panel: depends on the breed ({key[1]} = {tier} energy)")
        if reasons:
            change(pet_id, "exercise", old, value, "; ".join(reasons))
            df.at[i, "exercise"] = value

    # ---- 6. near-identical pets --------------------------------------------------------
    if not args.keep_duplicates:
        names = sorted(set(df["pet_name"]))
        for _, group in df.groupby(["species_code", "pet_breed"]):
            seen = set()
            for i in group.index:
                name = df.at[i, "pet_name"]
                if name in seen:
                    new = rng.choice([n for n in names if n not in seen and n != name])
                    change(df.at[i, "pet_id"], "pet_name", name, new, f'Same name used twice within {df.at[i, "pet_breed"]}')
                    df.at[i, "pet_name"] = name = new
                seen.add(name)

        attributes = [c for c in df.columns if c not in NOT_ATTRIBUTES and c != "pet_size_original"]
        seen_rows = set()
        for i in df.index:
            row_key = tuple(df.at[i, c] for c in attributes)
            tries = 0
            while row_key in seen_rows and tries < 100:
                tries += 1
                column = rng.choice(REDRAW_COLUMNS)
                old = df.at[i, column]
                new = rng.choice(sorted(set(df[column])))
                if new == old:
                    continue
                df.at[i, column] = new
                change(df.at[i, "pet_id"], column, old, new, "Panel: pets that were identical in every attribute")
                row_key = tuple(df.at[i, c] for c in attributes)
            seen_rows.add(row_key)

    # ---- write the files -----------------------------------------------------------------
    columns = []
    for column in source_columns(df):
        columns.append(column)
    df = df[columns]
    df.to_csv(demo / "demo_pets_revised.csv", index=False, encoding=encoding)

    with open(demo / "revision_changes.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["pet_id", "column", "old_value", "new_value", "reason"])
        writer.writeheader()
        writer.writerows(changes)

    reference = []
    for (species_code, breed), (size, basis, detail) in sorted(info.items()):
        tier = ENERGY_TIER[(species_code, breed)]
        reference.append({
            "species": SPECIES_LABEL[species_code], "breed": breed, "size_class": size, "size_basis": basis,
            "size_detail": detail, "model_size_label": MODEL_SIZE[size], "exercise_energy_tier": tier,
            "exercise_allowed": " / ".join(TIER_ALLOWED[tier]), "pets_in_csv": int(((df["species_code"] == species_code) & (df["pet_breed"] == breed)).sum()),
        })
    with open(demo / "breed_size_reference.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(reference[0].keys()))
        writer.writeheader()
        writer.writerows(reference)

    with open(demo / "data_dictionary.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["column", "meaning_after_clarification", "values", "still_to_confirm"])
        writer.writerows(DATA_DICTIONARY)

    # ---- summary ---------------------------------------------------------------------------
    by_reason = pd.DataFrame(changes).groupby("column").size().to_dict()
    print(f"{len(df)} pets written to {demo / 'demo_pets_revised.csv'}")
    print(f"{len(changes)} value changes logged in {demo / 'revision_changes.csv'}:")
    for column, count in sorted(by_reason.items()):
        print(f"   {column:<24}{count}")
    print(f"\nSizes now: {df['pet_size'].value_counts().to_dict()}")
    estimated = sorted({f'{s}/{b}' for (s, b), (_, basis, _) in info.items() if basis == ESTIMATED})
    print(f"\nBreeds classified by ESTIMATE (not on your charts), please verify in breed_size_reference.csv:\n   " + ", ".join(estimated))


def source_columns(df):
    """Original column order, with pet_type replaced by species + species_code and the new size columns after pet_size."""
    order = []
    for column in pd.read_csv.__self__ if False else list(df.columns):
        pass
    original = [c for c in df.columns if c not in
                ("species", "species_code", "pet_size_original", "pet_size_basis", "pet_size_note", "pet_size_model")]
    for column in original:
        if column == "pet_type":
            order += ["species", "species_code"]
        elif column == "pet_size":
            order += ["pet_size", "pet_size_basis", "pet_size_note", "pet_size_model", "pet_size_original"]
        else:
            order.append(column)
    return [c for c in order if c != "pet_type"]


DATA_DICTIONARY = [
    ["species", "Species of the pet: Feline (Cat) or Canine (Dog). Replaces the old column pet_type.",
     "Feline (Cat) | Canine (Dog)", ""],
    ["species_code", "The same species as one word (Cat / Dog). This is the value stored in the database and used by the website.",
     "Cat | Dog", ""],
    ["pet_size", "Objective adult size class of the BREED (not of the individual animal). It does not depend on age, sex, "
                 "lifestyle, environment or body condition: a German Shepherd puppy is still Large and an obese Chihuahua is still Toy. "
                 "Dogs use the weight classes of the dog size chart: Toy (under 10 lbs), Small (10-25), Medium (25-45), "
                 "Medium-Large (45-60), Large (60-100), Giant (over 100). Cats use the cat chart: Small, Medium, Large.",
     "Toy | Small | Medium | Medium-Large | Large | Giant", "Your note lists five classes (no Large); the dog chart has six. Confirm that Large is kept."],
    ["pet_size_basis", "Where the size class comes from: the breed size chart, or an estimate from typical adult weight.",
     "From your breed size chart | Estimated from typical adult weight - please verify", "Verify every 'Estimated' breed in breed_size_reference.csv."],
    ["pet_size_note", "The reasoning behind the class of that breed.", "text", ""],
    ["pet_size_model", "The matching label on the OLD 4-size scale (Tiny, Lap, Average, Big) that the trained recommender understands. "
                       "Temporary bridge only; the recommender should be retrained on the new scale and the preference form "
                       "options changed to match.", "old 4-size labels", ""],
    ["pet_size_original", "The size label this file had before the revision (kept for traceability).", "old 4-size labels", ""],
    ["pet_temperament", "Behaviour style of the pet. 'Low daily energy' means calm and relaxed with little need for activity; "
                        "it does NOT mean lethargic or unwell.", "7 descriptions", ""],
    ["grooming_frequency_dup", "How often the pet is groomed, counted per MONTH (not per week). Grooming is done both by a "
                               "professional and at home. Answered on a 1-5 scale.", "1-5",
     "You did not answer 'self-grooming or by bath?'. Decide whether grooming means bathing, self-grooming or both."],
    ["home_grooming", "How much grooming the owner does at home (1-5 scale).", "1-5", "Confirm the meaning of 1 and 5 on the scale."],
    ["petshop_visit", "How often the pet visits for care outside the home. Your answer for the vet-clinic branch: wellness "
                      "check-up.", "1-5",
     "Pet shop or veterinary clinic? If a pet shop, which services are included (grooming, boarding, ...)? Please specify."],
    ["outdoor_frequency", "How often the pet goes outdoors. 'None (Indoor activity/exercise only)' is only valid when the housing is "
                          "Indoor.", "None | Twice a week | More than two times a week | Once a day | Twice a day", ""],
    ["housing", "Where the pet lives: Indoor (no open space), Outdoor (house with open space), or Both.",
     "Indoor | Outdoor | Both", ""],
    ["exercise", "Total exercise per day: outdoor and indoor activities and walking/strolls. Never more than 2 hours, and "
                 "it depends on the breed (see exercise_energy_tier in breed_size_reference.csv).",
     "Less than 30 mins | 30 minutes to 1 hour | 1 - 2 hours", "Energy tier of each breed is a general-profile estimate: please verify."],
]


if __name__ == "__main__":
    main()
"""
Fills in the details your demo pets are missing (housing, exercise, temperament, activity level, ...).

Why they are empty: load_demo_pets.py copies only the basic columns (name, species, breed, age, gender, size,
area, good with kids / pets) into the `pets` table and writes `model_features` as {}. The recommender reads
temperament, activity level, alone tolerance, exercise, housing and outdoor time from `model_features`, and the
website shows them from there too. This script reads the same CSV again and writes SQL that fills those columns
for the pets that are already in your table (matched by external_id, DEMO001 ...). Nothing is inserted or deleted.

It only uses columns that exist in demo_pets/demo_pets_augmented.csv and tells you which ones it found, so you
can see exactly what will be filled and what the CSV does not have.

Usage (Command Prompt, from the folder that contains demo_pets/):
    python fill_pet_details.py
Then open the Supabase SQL editor and run, in this order:
    demo_pets/sql/details_first5.sql     (a trial on 5 pets: check the result first)
    demo_pets/sql/details_01.sql, details_02.sql, ...

Check afterwards with:
    select external_id, size, provider_type, model_features from pets where is_demo order by external_id limit 5;
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

# CSV column -> key inside model_features (the keys the recommender and the dataset pets use)
FEATURE_TEXT = {
    "pet_temperament": "pet_temperament",
    "friendly_with_children": "friendly_with_children",
    "outdoor_frequency": "outdoor_frequency",
    "exercise": "exercise",
    "housing": "housing",
    "air_conditioned": "air_conditioned",
    "pet_size": "pet_size_raw",
    "pet_breed": "pet_breed_raw",
}
FEATURE_NUMBER = {  # 1-5 answers
    "pet_activity_level": "pet_activity_level",
    "alone_tolerance": "alone_tolerance",
    "interaction_other_animals": "interaction_other_animals",
    "home_grooming": "home_grooming",
    "petshop_visit": "petshop_visit",
    "feeding_care": "feeding_care",
    "grooming_frequency_dup": "grooming_frequency_dup",
}
EMPTY = {"", "nan", "none", "null", "n/a", "na"}


def clean_text(value):
    text = str(value).strip()
    return None if text.lower() in EMPTY else text


def clean_number(value):
    text = clean_text(value)
    if text is None:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    return int(number) if number.is_integer() else number


def short_size(label):
    """'Average pet-size (35.5cm - 61cm)' -> 'Average pet-size' (how your existing rows write sizes)."""
    return re.sub(r"\s*\(.*\)\s*$", "", label).strip() if label else None


def quote(text):
    return "'" + str(text).replace("'", "''") + "'"


def build_update(row):
    """One UPDATE for one demo pet. Only values the CSV really has are written, and columns that already
    hold a real value (size, provider_type, care_instructions) are left alone."""
    features = {}
    for column, key in FEATURE_TEXT.items():
        value = clean_text(row.get(column))
        if value is not None:
            features[key] = value
    for column, key in FEATURE_NUMBER.items():
        value = clean_number(row.get(column))
        if value is not None:
            features[key] = value

    sets = []
    size = short_size(clean_text(row.get("pet_size")))
    if size:
        sets.append(f"size = coalesce(nullif(size, ''), {quote(size)})")
    provider_type = clean_text(row.get("provider_type"))
    if provider_type:
        sets.append(f"provider_type = coalesce(provider_type, {quote(provider_type)})")
    care = clean_text(row.get("care_instructions"))
    if care:
        sets.append(f"care_instructions = coalesce(care_instructions, {quote(care)})")
    if features:
        sets.append(f"model_features = {quote(json.dumps(features, ensure_ascii=False))}")
    if not sets:
        return None, features
    ext = quote(row["pet_id"])
    return f"update pets set {', '.join(sets)} where external_id = {ext} and is_demo = true;", features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", default="demo_pets", help="folder with demo_pets_augmented.csv")
    parser.add_argument("--chunk", type=int, default=150, help="updates per SQL file")
    args = parser.parse_args()

    demo_dir = Path(args.demo)
    df = pd.read_csv(demo_dir / "demo_pets_augmented.csv", keep_default_na=False)
    print(f"{len(df)} pets in the CSV. Columns: {', '.join(df.columns)}\n")

    wanted = list(FEATURE_TEXT) + list(FEATURE_NUMBER) + ["provider_type", "care_instructions"]
    found = [c for c in wanted if c in df.columns]
    missing = [c for c in wanted if c not in df.columns]
    print("Details the CSV has (how many pets have a value):")
    for column in found:
        filled = sum(1 for v in df[column] if clean_text(v) is not None)
        print(f"  {column:<28} {filled}/{len(df)}")
    if missing:
        print(f"\nNot in the CSV, so they cannot be filled from it: {', '.join(missing)}")
    if not any(c in df.columns for c in list(FEATURE_TEXT)[:5] + list(FEATURE_NUMBER)[:3]):
        raise SystemExit("\nThe CSV has none of the detail columns, so there is nothing to fill in. "
                         "Send me the column names and we will decide how to generate them.")

    statements = []
    for row in df.to_dict("records"):
        statement, _ = build_update(row)
        if statement:
            statements.append(statement)

    out_dir = demo_dir / "sql"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("details_*.sql"):
        old.unlink()
    (out_dir / "details_first5.sql").write_text("-- Trial: the first 5 pets only\n" + "\n".join(statements[:5]) + "\n",
                                                encoding="utf-8")
    files = ["details_first5.sql"]
    for n, start in enumerate(range(0, len(statements), args.chunk), start=1):
        name = f"details_{n:02d}.sql"
        (out_dir / name).write_text(f"-- Pets {start + 1} to {min(start + args.chunk, len(statements))} of {len(statements)}\n"
                                    + "\n".join(statements[start:start + args.chunk]) + "\n", encoding="utf-8")
        files.append(name)
    print(f"\nWrote {len(statements)} updates to {out_dir}: {', '.join(files)}")
    print("Run details_first5.sql in the Supabase SQL editor first and check it, then the others.")


if __name__ == "__main__":
    main()
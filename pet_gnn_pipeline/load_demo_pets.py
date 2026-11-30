"""
Load the augmented test pets into the Supabase `pets` table (and their photos into Storage).

What it does, in order
  1. Reads demo_pets/demo_pets_augmented.csv (made by augment_demo_pets.py) and maps each pet onto your `pets`
     columns, following the table's own rules:
        source 'provider' + a real provider_id        species in Dog/Cat/Rabbit/Bird/Hamster/Guinea Pig/Fish
        gender 'Male' / 'Female'                      status 'Available'   is_hidden false
        age text like '4 years' (1-40 chars)          size / area written the way your existing rows write them
        external_id 'DEMO001'... (unique)             model_features {}    is_demo true
        photo_path / photo_paths = '<provider_id>/<pet id>.jpg' in your photo bucket
  2. Checks every row against those rules BEFORE anything is sent.
  3. (not --dry-run) uploads the photos and upserts the rows. It is safe to run twice: ids are derived from the
     external_id, so a second run updates the same rows instead of adding duplicates.

Values the CSV cannot supply
  vaccinated / spayed_neutered / house_trained are required in your table but are not in the data. By default they
  are generated at random with a fixed seed (--health random); use --health false to set them all to false.
  They are invented test values. good_with_kids comes from friendly_with_children; good_with_pets from
  interaction_other_animals (4-5 = true).

The rows keep is_demo = true in the database (the website does not have to show it), so you can find and remove
all of them at any time:  python load_demo_pets.py --delete-demo --bucket <bucket>

BEFORE YOU RUN IT FOR REAL
  - Create a dedicated TEST provider account on the site (register as a provider) and use its id from the
    `profiles` table. Do not attach the test pets to a real person's account.
  - pip install supabase
  - Set two environment variables in the same terminal (Windows Command Prompt):
        set SUPABASE_URL=https://YOUR-PROJECT.supabase.co
        set SUPABASE_SERVICE_KEY=your-service-role-key
    The service-role key bypasses all security rules. Keep it on your computer only: never paste it into a chat,
    never commit it, never put it in the website's .env.
  - Try --limit 5 first and look at the website before loading everything.

Usage
    python load_demo_pets.py --provider-id <uuid> --dry-run                      # no network; writes a preview CSV
    python load_demo_pets.py --provider-id <uuid> --sql                          # SQL files for the Supabase SQL editor
    python load_demo_pets.py --provider-id <uuid> --sql --no-photos              # same, pets without pictures
    python load_demo_pets.py --provider-id <uuid> --bucket <bucket> --limit 5    # first 5 pets only
    python load_demo_pets.py --provider-id <uuid> --bucket <bucket>              # all of them
    python load_demo_pets.py --delete-demo --bucket <bucket>                     # remove every demo pet again
"""
import argparse
import json
import os
import random
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ALLOWED_SPECIES = {"Dog", "Cat", "Rabbit", "Bird", "Hamster", "Guinea Pig", "Fish"}
ALLOWED_GENDER = {"Male", "Female"}
ALLOWED_STATUS = {"Available", "Pending", "Adopted"}
NAMESPACE = uuid.UUID("6f1c2d3e-0a4b-4c5d-8e9f-a1b2c3d4e5f6")   # fixed, so ids never change between runs
AGE_RE = re.compile(r"^\s*\d+(\.\d+)?\s*(year|years|yr|yrs|month|months|mo)\s*$", re.I)


# ---------------------------------------------------------------------------
# Mapping helpers
# ---------------------------------------------------------------------------
def make_age(value, rng, unmapped):
    """Your table stores age as text like '4 years' / '1 year'. Keep values already in that style; turn
    life-stage words into a plausible number."""
    v = str(value or "").strip()
    if AGE_RE.match(v):
        return v
    low = v.lower()
    if re.search(r"puppy|kitten|baby|young|less than|under|<", low):
        return rng.choice(["3 months", "6 months", "8 months", "1 year"])
    if re.search(r"senior|old|elder", low):
        return rng.choice(["8 years", "9 years", "10 years", "11 years"])
    if re.search(r"adult|mature|prime", low):
        return rng.choice(["2 years", "3 years", "4 years", "5 years"])
    m = re.search(r"(\d+)", v)
    if m:
        n = int(m.group(1))
        return f"{n} year" if n == 1 else f"{n} years"
    unmapped.add(v)
    return (v[:40] or "2 years")


def map_size(value, db_sizes):
    v = str(value or "").strip()
    if not v or not db_sizes or v in db_sizes:
        return v or None
    low = v.lower()
    for word, synonyms in (("tiny", ["tiny"]), ("small", ["small"]), ("average", ["average", "medium"]),
                           ("large", ["large"])):
        if any(s in low for s in synonyms):
            for candidate in db_sizes:
                if word in candidate.lower():
                    return candidate
    return None


def map_area(value, db_areas):
    v = str(value or "").strip()
    if not v:
        return None
    if v in db_areas:
        return v
    # your existing rows write areas as 'Caloocan, Metro Manila'
    return v if "Metro Manila" in v else f"{v}, Metro Manila"


def yes_no(value, rng, p_yes=0.6):
    v = str(value or "").strip().lower()
    if v in ("yes", "true", "1"):
        return True
    if v in ("no", "false", "0"):
        return False
    return rng.random() < p_yes


def validate_row(row):
    """The rules of the pets table (from its CHECK constraints), applied before anything is sent."""
    errors = []
    if row["species"] not in ALLOWED_SPECIES:
        errors.append(f"species {row['species']!r} not allowed")
    if row["gender"] not in ALLOWED_GENDER:
        errors.append(f"gender {row['gender']!r} must be Male or Female")
    if row["status"] not in ALLOWED_STATUS:
        errors.append(f"status {row['status']!r} not allowed")
    for col, lo, hi in (("age", 1, 40), ("breed", 1, 80), ("name", 1, 60)):
        n = len(str(row[col]).strip())
        if not lo <= n <= hi:
            errors.append(f"{col} length {n} outside {lo}-{hi}")
    if row["source"] == "provider" and not row["provider_id"]:
        errors.append("source 'provider' needs a provider_id")
    if len(row["photo_paths"]) > 5:
        errors.append("more than 5 photo_paths")
    return errors


def build_rows(df, provider_id, provider_name, db_sizes, db_areas, health, seed, photo_style="uuid", no_photos=False):
    rng = random.Random(seed)
    unmapped_age, bad_size, bad_gender = set(), set(), 0
    rows = []
    for r in df.to_dict("records"):
        pet_uuid = str(uuid.uuid5(NAMESPACE, r["pet_id"]))
        # 'uuid': <provider>/<uuid>.jpg (used by the upload script); 'pet_id': <provider>/DEMO001.jpg (easy to
        # upload by hand, because the file names match the images folder)
        photo = f"{provider_id}/{pet_uuid if photo_style == 'uuid' else r['pet_id']}.jpg"
        gender = str(r.get("pet_sex", "")).strip().capitalize()
        if gender not in ALLOWED_GENDER:
            bad_gender += 1
            gender = rng.choice(sorted(ALLOWED_GENDER))
        size = map_size(r.get("pet_size"), db_sizes)
        if size is None and str(r.get("pet_size", "")).strip():
            bad_size.add(str(r["pet_size"]))
        interaction = pd.to_numeric(r.get("interaction_other_animals"), errors="coerce")
        if health == "random":
            vacc, spay, trained = rng.random() < 0.7, rng.random() < 0.5, rng.random() < 0.6
        else:
            vacc = spay = trained = False
        now = datetime.now(timezone.utc).isoformat()
        rows.append({
            "id": pet_uuid, "provider_id": provider_id, "provider_name": provider_name, "source": "provider",
            "external_id": r["pet_id"], "name": str(r["pet_name"]).strip(), "species": str(r["pet_type"]).strip(),
            "breed": str(r["pet_breed"]).strip(), "age": make_age(r.get("pet_age"), rng, unmapped_age),
            "gender": gender, "size": size, "color": None, "area": map_area(r.get("area"), db_areas),
            "vaccinated": vacc, "spayed_neutered": spay, "house_trained": trained,
            "good_with_kids": yes_no(r.get("friendly_with_children"), rng),
            "good_with_pets": (bool(interaction >= 4) if pd.notna(interaction) else rng.random() < 0.5),
            "description": None, "special_needs": None, "photo_path": photo, "status": "Available",
            "created_at": now, "updated_at": now, "is_hidden": False, "photo_url": None, "provider_type": None,
            "care_instructions": None, "model_features": {}, "photo_paths": [photo], "is_demo": True,
            "_image_file": r["photo_file"],
        })
    if no_photos:
        for row in rows:
            row["photo_path"], row["photo_paths"] = None, []
    notes = []
    if unmapped_age:
        notes.append(f"Age labels left as they were (check them): {sorted(unmapped_age)}")
    if bad_size:
        notes.append(f"Sizes with no match in your table, left empty: {sorted(bad_size)}")
    if bad_gender:
        notes.append(f"{bad_gender} pets had no Male/Female value; one was picked at random")
    return rows, notes


def sql_literal(key, value):
    """One value as a SQL literal. Array and jsonb values are written as plain quoted literals so Postgres
    picks the column's own type."""
    if key in ("created_at", "updated_at"):
        return "now()"
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if key == "model_features":
        return "'{}'"
    if isinstance(value, list):
        items = ",".join('"' + str(x).replace("\\", "\\\\").replace('"', '\\"') + '"' for x in value)
        return "'{" + items + "}'"
    return "'" + str(value).replace("'", "''") + "'"


def write_sql_files(rows, out_dir, chunk=100):
    """pets_import_first5.sql (a trial) and pets_import_01.sql, 02, ... (100 pets each) for the SQL editor."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("pets_import_*.sql"):
        old.unlink()
    cols = [k for k in rows[0] if not k.startswith("_")]
    head = "insert into pets (" + ", ".join(cols) + ")\nvalues\n"
    tail = "\non conflict (external_id) do nothing;\n"

    def statement(batch):
        values = ",\n".join("(" + ", ".join(sql_literal(c, r[c]) for c in cols) + ")" for r in batch)
        return head + values + tail

    files = []
    trial = out_dir / "pets_import_first5.sql"
    trial.write_text("-- Trial: the first 5 pets only\n" + statement(rows[:5]), encoding="utf-8")
    files.append(trial)
    for n, start in enumerate(range(0, len(rows), chunk), start=1):
        path = out_dir / f"pets_import_{n:02d}.sql"
        path.write_text(f"-- Pets {start + 1} to {min(start + chunk, len(rows))} of {len(rows)}\n"
                        + statement(rows[start:start + chunk]), encoding="utf-8")
        files.append(path)
    return files


def client_from_env():
    url, key = os.environ.get("SUPABASE_URL"), os.environ.get("SUPABASE_SERVICE_KEY")
    if not url or not key:
        raise SystemExit("Set SUPABASE_URL and SUPABASE_SERVICE_KEY first (see the top of this file).")
    try:
        from supabase import create_client
    except ImportError:
        raise SystemExit("Run: pip install supabase")
    return create_client(url, key)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", default="demo_pets", help="folder with demo_pets_augmented.csv and images/")
    parser.add_argument("--provider-id", help="uuid of the TEST provider (profiles.id)")
    parser.add_argument("--provider-name", default=None, help="text for the provider_name column (optional)")
    parser.add_argument("--bucket", help="name of the Storage bucket that holds pet photos")
    parser.add_argument("--health", choices=["random", "false"], default="random")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0, help="only the first N pets (try 5 first)")
    parser.add_argument("--dry-run", action="store_true", help="no network: check and write a preview CSV only")
    parser.add_argument("--sql", action="store_true",
                        help="no network: write SQL files to paste into the Supabase SQL editor (photos uploaded by hand)")
    parser.add_argument("--no-photos", action="store_true", help="leave photo_path empty (with --sql): pets without pictures")
    parser.add_argument("--delete-demo", action="store_true", help="remove every demo pet (and its photos)")
    args = parser.parse_args()

    if args.delete_demo:
        if not args.bucket:
            raise SystemExit("--delete-demo needs --bucket so the photos can be removed too")
        client = client_from_env()
        found = client.table("pets").select("id,photo_paths").eq("is_demo", True).like("external_id", "DEMO%").execute().data
        paths = [p for row in found for p in (row.get("photo_paths") or [])]
        if paths:
            client.storage.from_(args.bucket).remove(paths)
        client.table("pets").delete().eq("is_demo", True).like("external_id", "DEMO%").execute()
        print(f"Removed {len(found)} demo pets and {len(paths)} photos.")
        return

    if not args.provider_id:
        raise SystemExit("--provider-id is required (the id of your TEST provider in the profiles table)")
    try:
        uuid.UUID(args.provider_id)
    except ValueError:
        raise SystemExit("--provider-id must be a uuid like 4ed5f26e-b28b-454d-9722-c966222e913e")

    demo_dir = Path(args.demo)
    df = pd.read_csv(demo_dir / "demo_pets_augmented.csv", keep_default_na=False)
    if args.limit > 0:
        df = df.head(args.limit)

    client, db_sizes, db_areas = None, set(), set()
    if not args.dry_run and not args.sql:
        if not args.bucket:
            raise SystemExit("--bucket is required (use --dry-run to skip uploading)")
        client = client_from_env()
        who = client.table("profiles").select("id,role").eq("id", args.provider_id).execute().data
        if not who or who[0]["role"] != "provider":
            raise SystemExit("That id is not a provider in the profiles table.")
        existing = client.table("pets").select("size,area").neq("is_demo", True).limit(1000).execute().data
        db_sizes = {r["size"] for r in existing if r.get("size")}
        db_areas = {r["area"] for r in existing if r.get("area")}
        print(f"Existing sizes in your table: {sorted(db_sizes)}")

    rows, notes = build_rows(df, args.provider_id, args.provider_name, db_sizes, db_areas, args.health, args.seed,
                             photo_style="pet_id" if args.sql else "uuid", no_photos=args.no_photos)
    problems = [(r["external_id"], e) for r in rows for e in validate_row(r)]
    print(f"{len(rows)} pets prepared; {len(problems)} rule violation(s).")
    for n in notes:
        print("  note:", n)
    for ext, err in problems[:20]:
        print(f"  PROBLEM {ext}: {err}")
    if problems:
        raise SystemExit("Fix the problems above first; nothing was sent.")

    preview = pd.DataFrame([{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()}
                            for r in rows])
    preview.to_csv(demo_dir / "pets_import_preview.csv", index=False)
    print(f"Preview written to {demo_dir / 'pets_import_preview.csv'}")
    print(preview[["external_id", "name", "species", "breed", "age", "gender", "size", "area"]].head(5).to_string(index=False))
    if args.dry_run:
        print("\nDry run only: nothing was uploaded or inserted.")
        return
    if args.sql:
        files = write_sql_files(rows, demo_dir / "sql")
        print(f"\nWrote {len(files)} SQL files to {demo_dir / 'sql'}: " + ", ".join(f.name for f in files[:3]) + " ...")
        used_sizes = sorted({r["size"] for r in rows if r["size"]})
        print(f"\nSizes used: {used_sizes}")
        print("Compare with your table (run: select distinct size from pets;). If a size is spelled differently there, "
              "tell me and I will map it.")
        if args.no_photos:
            print("Photos: none (photo_path left empty).")
        else:
            print(f"Photos: upload the files in {demo_dir / 'images'} into the bucket folder '{args.provider_id}/' "
                  f"(file names DEMO001.jpg ...). The rows already point to those names.")
        return

    storage = client.storage.from_(args.bucket)
    for i, r in enumerate(rows, start=1):
        data = (demo_dir / r["_image_file"]).read_bytes()
        storage.upload(r["photo_path"], data, {"content-type": "image/jpeg", "upsert": "true"})
        if i % 50 == 0:
            print(f"  uploaded {i}/{len(rows)} photos")
    payload = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    for start in range(0, len(payload), 50):
        client.table("pets").upsert(payload[start:start + 50], on_conflict="id").execute()
    print(f"Done: {len(rows)} pets and photos loaded. Open the guardian page to check them.")


if __name__ == "__main__":
    main()
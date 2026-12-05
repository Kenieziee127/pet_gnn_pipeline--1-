#!/usr/bin/env python3
"""
Updates the demo pets that are ALREADY in Supabase (photos included) to the new dataset.
It compares the old CSV (what is in Supabase now) with the new CSV and changes only the
values that differ. Photos, ids, and every other column or JSON key are left alone.
Pets that are not demo pets are never touched.

Needs only Python 3 (no packages).

    export SUPABASE_URL=https://xxxx.supabase.co
    export SUPABASE_SERVICE_KEY=...      # service_role key. Keep it private.

    python update_demo_pets_supabase.py --dry-run --check-encoder ../pet_gnn_pipeline/api
    python update_demo_pets_supabase.py                  # does it; saves a backup file first
    python update_demo_pets_supabase.py --undo demo_pets_backup_20261205_2140.json

How each Supabase row is matched to a CSV pet (first one that works):
  1. a DEMO001-style id found in the row's photo path, model_features or id-like columns
  2. the original photo name (for example Abyssinian_212.jpg) found in the photo path
  3. same name + species + breed + sex + age + size as the OLD csv, if that is unique
--dry-run prints how many were matched and how.
"""
import argparse
import csv
import datetime
import json
import os
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter

SUPABASE_URL = os.getenv("SUPABASE_URL", "").rstrip("/")
SUPABASE_KEY = os.getenv("SUPABASE_SERVICE_KEY", "")

TOP_COLUMNS = {  # csv column -> pets column
    "pet_name": "name", "pet_age": "age", "pet_size": "size", "pet_sex": "gender",
    "pet_breed": "breed", "provider_type": "provider_type",
}
FEATURE_COLUMNS = [  # csv column -> same key inside model_features
    "pet_temperament", "exercise", "housing", "pet_activity_level", "air_conditioned",
    "alone_tolerance", "home_grooming", "petshop_visit", "feeding_care",
    "grooming_frequency_dup", "outdoor_frequency", "friendly_with_children", "interaction_other_animals",
]
INT_FEATURES = {"pet_activity_level", "alone_tolerance", "home_grooming", "petshop_visit",
                "feeding_care", "grooming_frequency_dup", "interaction_other_animals"}
DEMO_ID = re.compile(r"DEMO\d{3,}", re.I)


# ---------------------------------------------------------------------------
# Supabase
# ---------------------------------------------------------------------------
def call(method, path, body=None, headers=None):
    if not (SUPABASE_URL and SUPABASE_KEY):
        sys.exit("Set SUPABASE_URL and SUPABASE_SERVICE_KEY first.")
    request = urllib.request.Request(
        SUPABASE_URL + path, method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"apikey": SUPABASE_KEY, "Authorization": f"Bearer {SUPABASE_KEY}",
                 "Content-Type": "application/json", **(headers or {})},
    )
    # Every call here is safe to repeat, so a timeout or a server hiccup is simply tried again.
    for attempt in range(1, 6):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code < 500 or attempt == 5:
                sys.exit(f"Supabase answered {error.code} for {method} {path.split('?')[0]}:\n{error.read().decode()[:800]}")
        except OSError as error:  # timeouts, dropped connections
            if attempt == 5:
                sys.exit(f"Could not reach Supabase after 5 tries ({error}). Run the same command again; it continues where it stopped.")
        print(f"  (no answer, trying again {attempt}/4 ...)")
        time.sleep(2 * attempt)


def fetch_all_pets():
    rows, offset = [], 0
    while True:
        page = json.loads(call("GET", f"/rest/v1/pets?select=*&order=id&limit=1000&offset={offset}"))
        rows += page
        if len(page) < 1000:
            return rows
        offset += 1000


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {r["pet_id"]: r for r in csv.DictReader(f)}


def clean(value):
    return "" if value is None else str(value).strip()


def parse_features(value):
    if isinstance(value, dict):
        return dict(value), False
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            return (parsed if isinstance(parsed, dict) else {}), True
        except ValueError:
            pass
    return {}, False


def site_area(area):
    if "," in area:
        return area
    return re.sub(r"\s*\((north|south)\)\s*$", "", area, flags=re.I).strip() + ", Metro Manila"


def sig(name, species, breed, gender, age, size):
    return tuple(clean(x).lower() for x in (name, species, breed, gender, age, size))


# ---------------------------------------------------------------------------
# Matching Supabase rows to csv pets
# ---------------------------------------------------------------------------
def match_rows(db_rows, before, after):
    ids = set(before)
    by_image = {}
    for pid, r in before.items():
        stem = pathlib.Path(r.get("original_image", "")).stem.lower()
        if stem:
            by_image.setdefault(stem, []).append(pid)
    by_sig = {}  # details as in the old csv, and as in the new csv (so a second run still finds them)
    for table, species_col in ((before, "pet_type"), (after, "species")):
        seen = {}
        for pid, r in table.items():
            seen.setdefault(sig(r["pet_name"], r.get(species_col), r["pet_breed"], r["pet_sex"], r["pet_age"], r["pet_size"]), []).append(pid)
        for key, pids in seen.items():
            by_sig.setdefault(key, []).extend(pids if len(pids) == 1 else [None, None])

    matches, how = {}, Counter()
    for row in db_rows:
        mf, _ = parse_features(row.get("model_features"))
        blob = " ".join(clean(x) for x in [row.get("photo_path"), row.get("photo_paths"), row.get("pet_id"),
                                           row.get("demo_id"), row.get("external_id"), json.dumps(mf, default=str)])
        found = next((m.upper() for m in DEMO_ID.findall(blob) if m.upper() in ids), None)
        method = "demo id"
        if not found:
            photo = (clean(row.get("photo_path")) + " " + clean(row.get("photo_paths"))).lower()
            hits = [pid for stem, pids in by_image.items() if stem in photo and len(pids) == 1 for pid in pids]
            found, method = (hits[0] if len(hits) == 1 else None), "photo name"
        if not found:
            hits = set(by_sig.get(sig(row.get("name"), row.get("species"), row.get("breed"), row.get("gender"),
                                      row.get("age"), row.get("size")), []))
            found, method = (next(iter(hits)) if len(hits) == 1 else None), "same details"
        if found:
            if found in matches:
                matches[found] = None  # two rows claim the same pet: touch neither
            else:
                matches[found] = row
                how[method] += 1
    return {k: v for k, v in matches.items() if v is not None}, how


# ---------------------------------------------------------------------------
# What changes for one pet
# ---------------------------------------------------------------------------
def csv_changes(b, a):
    changes = {}
    for col in [*TOP_COLUMNS, *FEATURE_COLUMNS, "area"]:
        if col in b and col in a and clean(b[col]) != clean(a[col]):
            changes[col] = clean(a[col])
    if clean(b.get("pet_type")) != clean(a.get("species")) and a.get("species"):
        changes["species"] = clean(a["species"])
    return changes


def plan_patch(row, after, changes):
    patch, (mf, mf_was_text), mf_changed = {}, parse_features(row.get("model_features")), False
    for col, new in changes.items():
        if col in TOP_COLUMNS:
            if clean(row.get(TOP_COLUMNS[col])) != new:
                patch[TOP_COLUMNS[col]] = new
        elif col == "species":
            if clean(row.get("species")) != new:
                patch["species"] = new
        elif col == "area":
            target = site_area(new) if "," in clean(row.get("area")) else new
            if clean(row.get("area")) != target:
                patch["area"] = target
        elif col in FEATURE_COLUMNS:
            value = int(new) if col in INT_FEATURES and new else new
            if col == "housing" and after.get("pet_primary_stay") == "Both":
                # those pets stay neutral for housing, exactly as the model was trained
                if "housing" in mf:
                    del mf["housing"]
                    mf_changed = True
            elif mf.get(col) != value:
                mf[col] = value
                mf_changed = True
        if col == "friendly_with_children" and bool(row.get("good_with_kids")) != (new == "Yes"):
            patch["good_with_kids"] = new == "Yes"
        if col == "interaction_other_animals" and new and bool(row.get("good_with_pets")) != (int(new) >= 4):
            patch["good_with_pets"] = int(new) >= 4
    if mf_changed:
        patch["model_features"] = json.dumps(mf) if mf_was_text else mf
    if patch and "updated_at" in row:  # the API notices changes through updated_at
        patch["updated_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    return patch


def check_encoder(api_dir, final_rows):
    sys.path.insert(0, str(pathlib.Path(api_dir).resolve()))
    import provider_pets  # noqa: E402  (the API's own module)

    report = provider_pets.new_report()
    for row in final_rows:
        provider_pets.encode_listing(row, report)
    if report:
        print("Labels the encoder does NOT recognise (they would score as neutral):")
        for field, values in sorted(report.items()):
            print(f"  {field}: {sorted(values)}")
        return False
    print(f"Encoder check passed: all {len(final_rows)} demo pets use labels the model recognises.")
    return True


# ---------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", default="demo_pets_augmented.csv", help="the csv that is in Supabase now")
    parser.add_argument("--after", default="demo_pets_v2.csv", help="the new csv")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check-encoder", metavar="API_DIR")
    parser.add_argument("--undo", metavar="BACKUP_JSON")
    args = parser.parse_args(argv)

    if args.undo:
        backup = json.load(open(args.undo, encoding="utf-8"))
        for row_id, old in backup["rows"].items():
            if "updated_at" in old:
                old["updated_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
            call("PATCH", f"/rest/v1/pets?id=eq.{row_id}", old, headers={"Prefer": "return=minimal"})
        print(f"Restored {len(backup['rows'])} pets from {args.undo}")
        return 0

    before, after = read_csv(args.before), read_csv(args.after)
    if set(before) != set(after):
        sys.exit("The two csv files do not have the same pet_ids.")
    db_rows = fetch_all_pets()
    matches, how = match_rows(db_rows, before, after)
    print(f"Supabase has {len(db_rows)} pets; {len(matches)} of {len(before)} csv pets found "
          f"({', '.join(f'{n} by {m}' for m, n in how.items()) or 'none'})")
    missing = sorted(set(before) - set(matches))
    if missing:
        print(f"Not found in Supabase ({len(missing)}), left alone: {', '.join(missing[:15])}{' ...' if len(missing) > 15 else ''}")
    if len(matches) < len(before) * 0.5:
        print("\nFewer than half were matched, so nothing will be changed. This is what a pets row looks like:")
        if db_rows:
            print(json.dumps({k: (str(v)[:60] if v is not None else None) for k, v in db_rows[0].items()}, indent=2))
        print("Send me that, with a photo_path example, and I will adjust the matching.")
        return 1

    plans, counts, finals = {}, Counter(), []
    for pid, row in matches.items():
        patch = plan_patch(row, after[pid], csv_changes(before[pid], after[pid]))
        merged = {**row, **{k: (json.loads(v) if k == "model_features" and isinstance(v, str) else v) for k, v in patch.items()}}
        finals.append(merged)
        if patch:
            plans[row["id"]] = (pid, row, patch)
            counts.update(k for k in patch if k != "updated_at")
    print(f"\n{len(plans)} pets need changes (the other {len(matches) - len(plans)} are already up to date):")
    for field, n in counts.most_common():
        print(f"  {field}: {n}")
    for row_id, (pid, row, patch) in list(plans.items())[:3]:
        shown = {k: v for k, v in patch.items() if k not in ("updated_at", "model_features")}
        print(f"  e.g. {pid}: {shown}")

    ok = check_encoder(args.check_encoder, finals) if args.check_encoder else True
    if args.dry_run:
        print("\nDry run: nothing was changed.")
        return 0 if ok else 1
    if not ok:
        print("Not changing anything until the labels above are recognised (see the encoder patch).")
        return 1
    if not plans:
        print("Nothing to do.")
        return 0

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    backup_path = f"demo_pets_backup_{stamp}.json"
    with open(backup_path, "w", encoding="utf-8") as f:
        json.dump({"rows": {rid: {k: row.get(k) for k in patch} for rid, (_, row, patch) in plans.items()}}, f, ensure_ascii=False)
    for row_id, (_, _, patch) in plans.items():
        call("PATCH", f"/rest/v1/pets?id=eq.{row_id}", patch, headers={"Prefer": "return=minimal"})
    print(f"\nUpdated {len(plans)} pets. Backup of the old values: {backup_path}  (undo with --undo {backup_path})")
    print("The API picks the changes up within PETS_SYNC_SECONDS (5 by default).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
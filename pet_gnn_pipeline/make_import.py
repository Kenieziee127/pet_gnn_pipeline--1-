import json, re, urllib.request
from collections import Counter, defaultdict

with urllib.request.urlopen("http://localhost:8000/pets") as r:
    data = json.load(r)
if not isinstance(data, list):
    data = next(v for v in data.values() if isinstance(v, list))


def q(v):
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    return "'" + str(v).replace("'", "''") + "'"


BREED_FIX = {"Shi Tzu": "Shih Tzu", "Labrador-Retriever": "Labrador",
             "Ascal": "Aspin", "Any Breed": "Unknown"}
KEEP_SINGLE = {"Budgerigar/Parakeet"}


def clean_breed(b):
    b = (b or "").strip()
    if b in KEEP_SINGLE:
        return b
    if re.search(r"[,+/&]|\band\b", b, re.I):
        return "Mixed"
    return BREED_FIX.get(b, b) or "Unknown"


def short_size(s):
    return re.sub(r"\s*\(.*\)", "", s or "").strip() or None


COLS = ["source", "external_id", "name", "species", "breed", "age", "gender",
        "size", "area", "provider_name", "provider_type", "photo_url",
        "vaccinated", "spayed_neutered", "house_trained",
        "good_with_kids", "good_with_pets", "description",
        "care_instructions", "status", "model_features"]

lines = [
    "alter table public.pets add column if not exists is_hidden boolean not null default false;",
    "alter table public.pets add column if not exists photo_url text;",
    "alter table public.pets add column if not exists provider_type text;",
    "alter table public.pets add column if not exists care_instructions text;",
    "alter table public.pets add column if not exists model_features jsonb not null default '{}'::jsonb;",
    "create unique index if not exists pets_source_external_id_uniq on public.pets (source, external_id) where external_id is not null;",
]

breed_species = defaultdict(Counter)
update_set = ", ".join(f"{c} = excluded.{c}" for c in COLS if c not in ("source", "external_id"))

skipped = []  # group listings (pet_type "Both") that the species rule rejects
imported = 0

for p in data:
    if p.get("pet_type") == "Both":
        skipped.append((p["pet_id"], p.get("pet_name")))
        continue

    breed = clean_breed(p.get("pet_breed"))
    breed_species[breed][p.get("pet_type")] += 1
    try:
        social = int(p.get("interaction_other_animals"))
    except (TypeError, ValueError):
        social = 0
    features = {
        "pet_breed_raw": p.get("pet_breed"),
        "pet_size_raw": p.get("pet_size"),
        "pet_temperament": p.get("pet_temperament"),
        "friendly_with_children": p.get("friendly_with_children"),
        "interaction_other_animals": p.get("interaction_other_animals"),
        "pet_activity_level": p.get("pet_activity_level"),
        "alone_tolerance": p.get("alone_tolerance"),
        "outdoor_frequency": p.get("outdoor_frequency"),
        "exercise": p.get("exercise"),
        "housing": p.get("housing"),
    }
    vals = [
        "dataset", p["pet_id"], p.get("pet_name"), p.get("pet_type"), breed,
        p.get("pet_age"), p.get("pet_sex"), short_size(p.get("pet_size")),
        p.get("area"), "Demo Shelter", p.get("provider_type"), p.get("photo_url"),
        False, False, False,
        p.get("friendly_with_children") == "Yes", social >= 3,
        p.get("pet_temperament"), p.get("care_instructions"), "Available",
    ]
    sql_vals = ", ".join(q(v) for v in vals) + ", " + q(json.dumps(features, ensure_ascii=False)) + "::jsonb"
    lines.append(
        f"insert into public.pets ({', '.join(COLS)}) values ({sql_vals}) "
        f"on conflict (source, external_id) where external_id is not null "
        f"do update set {update_set}, updated_at = now();"
    )
    imported += 1

with open("import_pets.sql", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print("wrote import_pets.sql with", imported, "pets")
for b in sorted(breed_species):
    print(b, dict(breed_species[b]))
print("skipped group listings:", skipped)
"""
Lets the recommender score the pets that providers add on the website.

Two jobs:
  1. fetch_available_provider_pets()  reads the Available pets providers listed
     from the Supabase `pets` table (plain HTTPS call, no extra packages).
  2. encode_listing()  turns one Supabase row into the exact node features the
     trained model expects for a pet, using the pipeline's own encoder
     (02_feature_engineering.py), so a listing gets the same kind of vector the
     survey pets got during training.

What the provider form collects (species, breed, age, sex, size, area, good with
kids / pets) is used directly. What it does NOT collect (temperament, activity
level, exercise, housing, alone tolerance, ...) is taken from the row's
`model_features` JSON when it has one, and otherwise left as "unknown", which the
encoder turns into the middle of the scale. Add those questions to the provider
form (saving them into `model_features` with the same keys the dataset pets use)
and the scores get sharper with no change here.

Environment variables (set on Render):
    SUPABASE_URL   e.g. https://abcdxyz.supabase.co
    SUPABASE_KEY   the key used to READ pets (see the notes in app.py)
    PHOTO_BUCKET   Storage bucket that holds the pet photos. Default: pet-photos (the website's bucket).
"""
import importlib.util
import json
import os
import re
import urllib.parse
import urllib.request
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from new_guardian import PIPELINE_DIR, fe  # fe = the pipeline's own encoder

SUPABASE_URL = os.getenv("SUPABASE_URL", "").rstrip("/")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "")
PHOTO_BUCKET = os.getenv("PHOTO_BUCKET", "pet-photos")

# Same settings the graph was built with (03_build_graph.py)
SIMILAR_K = 4
AUX_DIM = 4  # length of fe.pet_aux_vector()

# The form only has a "good with other pets" tick box, but the model was trained on a
# 1-5 scale. A tick is read as "4 out of 5"; no tick is read as "unknown" (not as "bad").
GOOD_WITH_PETS_SCORE = 4

COLUMNS = [
    "id", "name", "species", "breed", "age", "gender", "size", "area",
    "good_with_kids", "good_with_pets", "provider_type", "model_features",
    "is_hidden", "created_at", "updated_at", "photo_path", "photo_paths",
    "care_instructions", "provider_name",
]


def configured():
    return bool(SUPABASE_URL and SUPABASE_KEY)


# ---------------------------------------------------------------------------
# Reading the pets from Supabase
# ---------------------------------------------------------------------------

def fetch_available_provider_pets(timeout=8):
    """The pets providers added (source = provider) that are still Available."""
    if not configured():
        raise RuntimeError("SUPABASE_URL / SUPABASE_KEY are not set")
    query = urllib.parse.urlencode({
        "select": ",".join(COLUMNS),
        "source": "eq.provider",
        "status": "eq.Available",
        "order": "created_at.desc",
        "limit": "1000",
    })
    request = urllib.request.Request(
        f"{SUPABASE_URL}/rest/v1/pets?{query}",
        headers={
            "apikey": SUPABASE_KEY,
            "Authorization": f"Bearer {SUPABASE_KEY}",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        rows = json.loads(response.read().decode("utf-8"))
    return [row for row in rows if not row.get("is_hidden")]


# ---------------------------------------------------------------------------
# Wording helpers: the website's labels -> the encoder's vocabulary
# ---------------------------------------------------------------------------

def _canon(text):
    """Case-, spacing- and dash-insensitive form of a label."""
    t = str(text).lower().replace("\u2013", "-").replace("\u2014", "-")
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"\(\s+", "(", t)
    t = re.sub(r"\s+\)", ")", t)
    return re.sub(r"\s*-\s*", "-", t)


def _head(text):
    """The label without its trailing "(...)", so the website's short
    "Average pet-size" matches the survey's "Average pet-size (35.5cm - 61cm)"."""
    return re.sub(r"\s*\(.*\)\s*$", "", _canon(text)).strip()


def match_choice(value, table):
    """The encoder's own spelling of `value`, or None when it isn't recognised."""
    if value is None or not str(value).strip():
        return None
    wanted = _canon(value)
    for key in table:
        if _canon(key) == wanted:
            return key
    wanted_head = _head(value)
    for key in table:
        if _head(key) == wanted_head:
            return key
    return None


def _choice(report, field, value, table):
    if value is None or not str(value).strip():
        return None  # not provided -> the encoder's neutral value
    key = match_choice(value, table)
    if key is None:
        report[field].add(str(value))  # shown in the logs so the wording can be fixed
    return key


# The website stores age as free text ("4 years", "8 months") and size with its own wording,
# while the model was trained on the survey's age ranges and four size groups.
_AGE_NUMBER = re.compile(r"(\d+(?:\.\d+)?)\s*(years?|yrs?|months?|mos?)\b")
AGE_BUCKETS = [  # (younger than this many months, the survey's age range)
    (5, "puppy/kitten (less than 5 months)"),
    (8, "5 months old - 8 months old"),
    (12, "8 months old - 1 year old"),
    (60, "1 year old - 5 years old"),
]
AGE_OLDEST = "5 years old above"
SIZE_WORDS = [  # word found in the website's label -> the survey's size group
    ("tiny", "tiny pet-size"), ("lap", "lap pet-size"), ("small", "lap pet-size"),
    ("average", "average pet-size"), ("medium", "average pet-size"),
    ("big", "big pet-size"), ("large", "big pet-size"),
]


def _age_choice(report, value):
    """'4 years' / '8 months' / '1 year old - 5 years old' -> the survey's age range."""
    if value is None or not str(value).strip():
        return None
    key = match_choice(value, fe.AGE_LOOKUP)  # already one of the survey's own labels
    if key is not None:
        return key
    text = str(value).lower()
    label = None
    found = _AGE_NUMBER.search(text)
    if found:
        number, unit = float(found.group(1)), found.group(2)
        months = number if unit.startswith(("month", "mo")) else number * 12
        label = next((name for limit, name in AGE_BUCKETS if months < limit), AGE_OLDEST)
    elif re.search(r"puppy|kitten|baby|chick|young", text):
        label = AGE_BUCKETS[0][1]
    elif re.search(r"senior|elder|old", text):
        label = AGE_OLDEST
    key = match_choice(label, fe.AGE_LOOKUP) if label else None
    if key is None:
        report["age"].add(str(value))
    return key


def _size_choice(report, value):
    """'Small' / 'Average pet-size' / 'Big pet-size (61cm and above)' -> the survey's size group."""
    if value is None or not str(value).strip():
        return None
    key = match_choice(value, fe.SIZE_LOOKUP)
    if key is not None:
        return key
    text = str(value).lower()
    for word, label in SIZE_WORDS:
        if word in text:
            return match_choice(label, fe.SIZE_LOOKUP)
    report["size"].add(str(value))
    return None


def _scale(value):
    """A 1-5 answer as a number, or None when missing / out of range."""
    if value is None or str(value).strip() == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if 1 <= number <= 5 else None


def _as_int(value):
    """A 1-5 answer as a whole number for the response (None when missing)."""
    return None if value is None else int(round(float(value)))


def _features(row):
    mf = row.get("model_features")
    if isinstance(mf, str):
        try:
            mf = json.loads(mf)
        except ValueError:
            mf = None
    return mf if isinstance(mf, dict) else {}


def photo_url(path):
    """The public link of a photo, built the same way the website does it (the bucket is public).
    A value that is already a link is kept as it is."""
    if path is None or not str(path).strip():
        return None
    path = str(path).strip()
    if re.match(r"^https?://", path, re.I):
        return path
    return f"{SUPABASE_URL}/storage/v1/object/public/{urllib.parse.quote(PHOTO_BUCKET)}/{urllib.parse.quote(path, safe='/')}"


def photo_urls(row):
    """All photo links of a listing, joined with ';' (the format the dataset pets use)."""
    paths = row.get("photo_paths")
    if not isinstance(paths, list) or not paths:
        paths = [row.get("photo_path")] if row.get("photo_path") else []
    links = [link for link in (photo_url(p) for p in paths) if link]
    return ";".join(links) or None


def new_report():
    """Collects labels the encoder did not recognise: {field: {values}}."""
    return defaultdict(set)


# ---------------------------------------------------------------------------
# One listing -> node features
# ---------------------------------------------------------------------------

@dataclass
class EncodedListing:
    x: np.ndarray          # the pet node's input vector (shared + aux), same layout as training
    provider: np.ndarray   # the provider node's input vector
    frame_row: dict        # the row added to the API's pets table


def encode_listing(row, report):
    mf = _features(row)

    good_with_kids = mf.get("friendly_with_children")
    if good_with_kids is None:
        good_with_kids = "Yes" if row.get("good_with_kids") else "No"

    other_animals = _scale(mf.get("interaction_other_animals"))
    if other_animals is None and row.get("good_with_pets"):
        other_animals = GOOD_WITH_PETS_SCORE

    pet_row = {
        "pet_type": (row.get("species") or "").strip(),
        "pet_age": _age_choice(report, row.get("age")),
        "pet_size": _size_choice(report, mf.get("pet_size_raw") or row.get("size")),
        "pet_temperament": _choice(report, "temperament", mf.get("pet_temperament"), fe.TEMPERAMENT_LOOKUP),
        "exercise": _choice(report, "exercise", mf.get("exercise"), fe.EXERCISE_LOOKUP),
        "housing": _choice(report, "housing", mf.get("housing"), fe.HOUSING_LOOKUP),
        "pet_activity_level": _scale(mf.get("pet_activity_level")),
        "air_conditioned": mf.get("air_conditioned"),
        "pet_sex": row.get("gender"),
        "alone_tolerance": _scale(mf.get("alone_tolerance")),
        "home_grooming": _scale(mf.get("home_grooming")),
        "petshop_visit": _scale(mf.get("petshop_visit")),
        "feeding_care": _scale(mf.get("feeding_care")),
        "pet_breed": mf.get("pet_breed_raw") or row.get("breed"),
        "friendly_with_children": good_with_kids,
        "interaction_other_animals": other_animals,
        "grooming_frequency_dup": _scale(mf.get("grooming_frequency_dup")),
        "provider_type": row.get("provider_type"),
    }

    shared = fe.pet_feature_vector(pet_row)
    aux = fe.pet_aux_vector(pet_row)
    x = np.concatenate([shared, aux]).astype(np.float32)
    provider = fe.provider_feature_vector(pet_row)

    # What the website shows for a match. Only what the provider (or the model_features column) really
    # supplied is shown; the rest stays empty and the website says "Not provided".
    kids_shown = mf.get("friendly_with_children") or ("Yes" if row.get("good_with_kids") else None)
    frame_row = {
        "pet_id": str(row["id"]),
        "pet_name": row.get("name") or "",
        "pet_type": pet_row["pet_type"],
        "pet_breed": row.get("breed") or "",
        "pet_age": row.get("age") or "",
        "pet_sex": row.get("gender") or "",
        "pet_size": row.get("size") or mf.get("pet_size_raw") or "",
        "photo_urls": photo_urls(row),  # so the matches the API returns show their photos
        "area": row.get("area"),
        "provider_type": row.get("provider_type") or row.get("provider_name"),
        "pet_temperament": mf.get("pet_temperament"),
        "friendly_with_children": kids_shown,
        "interaction_other_animals": _as_int(other_animals),
        "pet_activity_level": _as_int(pet_row["pet_activity_level"]),
        "alone_tolerance": _as_int(pet_row["alone_tolerance"]),
        "outdoor_frequency": mf.get("outdoor_frequency"),
        "exercise": mf.get("exercise"),
        "housing": mf.get("housing"),
        "care_instructions": row.get("care_instructions"),
        "_origin": "provider",
    }
    return EncodedListing(x=x, provider=provider, frame_row=frame_row)


# ---------------------------------------------------------------------------
# The graph builder from the pipeline (03_build_graph.py), loaded on first use
# ---------------------------------------------------------------------------
_graph_builder = None


def graph_builder():
    global _graph_builder
    if _graph_builder is None:
        spec = importlib.util.spec_from_file_location("build_graph", PIPELINE_DIR / "03_build_graph.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _graph_builder = module
    return _graph_builder
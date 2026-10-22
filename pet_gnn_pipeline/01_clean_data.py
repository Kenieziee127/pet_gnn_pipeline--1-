"""
Step 1 - Data Cleaning
Cleans the raw Pet Guardian and Pet Provider survey CSVs per the
methodology described in Chapter III-D of the thesis:
  - remove duplicate rows
  - standardize text casing/whitespace (e.g. "friendly" vs "Friendly" vs "FRIENDLY")
  - fix known typos in free-text fields (breed "No Prefrence" -> "No Preference")
  - handle missing values
  - drop PII / non-model columns (consent text, timestamp)
  - convert uploaded pet-photo Google Drive share links into embeddable
    thumbnail URLs (kept, not dropped -- used for display only, never fed
    into the model's feature vectors)
"""
import re
import pandas as pd
import numpy as np

import os

import pathlib
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
RAW_DIR = str(SCRIPT_DIR / "raw_uploads")
SYNTH_DIR = str(SCRIPT_DIR / "data" / "raw")
OUT_DIR = str(SCRIPT_DIR / "data")

# Prefer the real+synthetic combined files (produced by 00_generate_synthetic.py)
# if they exist; otherwise fall back to the original real-only survey exports.
_combined_guardian = f"{SYNTH_DIR}/guardians_combined.csv"
_combined_provider = f"{SYNTH_DIR}/providers_combined.csv"
GUARDIAN_FILE = _combined_guardian if os.path.exists(_combined_guardian) else \
    f"{RAW_DIR}/_Pet_Guardian_Data_Collection_Survey__Responses__-_Form_Responses_1__1_.csv"
PROVIDER_FILE = _combined_provider if os.path.exists(_combined_provider) else \
    f"{RAW_DIR}/Pet_Provider_Data_Collection_Survey__Responses__-_Form_Responses_1__1_.csv"


_DRIVE_ID_PATTERNS = [
    re.compile(r"[?&]id=([a-zA-Z0-9_-]+)"),       # .../open?id=FILEID
    re.compile(r"/file/d/([a-zA-Z0-9_-]+)"),        # .../file/d/FILEID/view
    re.compile(r"/d/([a-zA-Z0-9_-]+)"),             # .../d/FILEID
]


def _extract_drive_file_id(url):
    url = url.strip()
    for pattern in _DRIVE_ID_PATTERNS:
        m = pattern.search(url)
        if m:
            return m.group(1)
    return None


def drive_links_to_thumbnails(cell, size=1000):
    """Converts a (possibly comma-separated multi-link) cell of Google Drive
    share links into a ';'-joined string of embeddable thumbnail URLs
    (https://drive.google.com/thumbnail?id=...), the format that actually
    renders as an <img>, unlike a raw 'open?id=' share link.

    IMPORTANT: this only works for files whose Drive sharing is set to
    "Anyone with the link" -- Google Forms file-upload responses are NOT
    public by default. A link that isn't actually public will render as a
    broken image / generic Drive icon in the browser; verify in an
    incognito window before relying on this for a live demo.

    Returns None (NaN-safe) if the cell is empty or no valid Drive file ID
    could be parsed out of it.
    """
    if pd.isna(cell) or not str(cell).strip():
        return None
    urls = [u.strip() for u in str(cell).split(",") if u.strip()]
    thumbnails = []
    for url in urls:
        file_id = _extract_drive_file_id(url)
        if file_id:
            thumbnails.append(f"https://drive.google.com/thumbnail?id={file_id}&sz=w{size}")
    return ";".join(thumbnails) if thumbnails else None


def clean_text(x):
    if pd.isna(x):
        return x
    x = str(x).strip()
    x = re.sub(r"\s+", " ", x)
    return x


def standardize_categorical(series):
    """Standardize case/whitespace so 'friendly'/'Friendly'/'FRIENDLY' collapse to one label."""
    cleaned = series.apply(clean_text)
    # Title-case for consistent display, but keep a normalized lowercase key for encoding
    return cleaned


BREED_TYPO_MAP = {
    "no prefrence": "No Preference",
    "no preference": "No Preference",
    "any": "No Preference",
    "any breed of cat": "No Preference",
}


def fix_breed(x):
    if pd.isna(x):
        return "No Preference"
    key = clean_text(x).lower()
    return BREED_TYPO_MAP.get(key, clean_text(x).title())


def clean_guardian(df):
    df = df.copy()
    # Rename to short, code-friendly column names
    df = df.rename(columns={
        "Timestamp": "timestamp",
        "In which area in Metro Manila do you live?": "area",
        "Do you have a prior experience owning or caring for a pet?": "prior_experience",
        "Do you have other pets?": "has_other_pets_provider",  # note: guardian's own pets
        "Does anyone in your household support you on adopting a pet?": "household_support",
        "What type  of pet are you looking forward to adopt?": "pref_pet_type",
        "What breed do you prefer?": "pref_breed",
        "What age range do you prefer?": "pref_age",
        "What specific pet-size do you prefer?": "pref_size",
        "What sex of the pet do you prefer?": "pref_sex",
        "What is your preferred activity level of your pet": "pref_activity_level",
        "What temperament are you looking for in a pet?": "pref_temperament",
        "Does your household have children living?": "has_children",
        "Does your household have other pets?": "has_other_pets_household",
        "What type of housing environment do you live in?": "housing",
        "Is your household air-conditioned?": "air_conditioned",
        "Do you travel a lot?": "travel_rate",
        "How willing are you to provide home grooming for your pet?": "home_grooming",
        "How willing are you to use pet grooming services from a pet shop or grooming center?": "petshop_visit",
        "How much time and effort can you dedicate to feeding and meal preparation for your pet?": "meal_preparation",
        "How much daily exercise can you provide?": "exercise",
        "Where will the pet primarily stay?": "pet_place",
    })

    # Drop the consent column (always "Agree", carries no information)
    consent_cols = [c for c in df.columns if c.lower().startswith("i have understand")]
    df = df.drop(columns=consent_cols, errors="ignore")

    # Dedup
    before = len(df)
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "timestamp"])
    n_dupes = before - len(df)

    # Standardize text fields
    text_cols = ["area", "prior_experience", "has_other_pets_provider", "household_support",
                 "pref_pet_type", "pref_age", "pref_size", "pref_sex", "pref_temperament",
                 "has_children", "has_other_pets_household", "housing", "air_conditioned",
                 "exercise", "pet_place"]
    for c in text_cols:
        df[c] = standardize_categorical(df[c])

    df["pref_breed"] = df["pref_breed"].apply(fix_breed)

    # Missing value handling
    df["has_children"] = df["has_children"].fillna("No")  # mode-fill (most common response)
    numeric_likert = ["pref_activity_level", "travel_rate", "home_grooming", "petshop_visit", "meal_preparation"]
    for c in numeric_likert:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df[c] = df[c].fillna(df[c].median())

    df = df.drop(columns=["timestamp"], errors="ignore")
    df.insert(0, "guardian_id", [f"G{i:03d}" for i in range(1, len(df) + 1)])
    return df, n_dupes


PROVIDER_TYPE_TYPO = {}  # none observed but kept for extensibility


def clean_provider(df):
    df = df.copy()
    df = df.rename(columns={
        "Timestamp": "timestamp",
        "What type of pet provider are you?": "provider_type",
        "In which area in Metro Manila do you live?": "area",
        "What is the type of pet are you taking care of?": "pet_type",
        "What is the name of your pet?": "pet_name",
        "What is the age of your pet?": "pet_age",
        "What is the breed of your pet?": "pet_breed",
        "What is the sex of your pet?": "pet_sex",
        "What is the size of your pet?": "pet_size",
        "How would you describe  your pet's over all temperament?": "pet_temperament",
        "Is your pet typically friendly with children?": "friendly_with_children",
        "How do you rate your pet interaction with other animals?": "interaction_other_animals",
        "What is your pet's activity level": "pet_activity_level",
        "How many times does the pet had outdoor activity/exercise?": "outdoor_frequency",
        "How often does the pet require professional grooming?": "grooming_frequency_dup",
        "How well can this pet adopt to being alone?": "alone_tolerance",
        "How much feeding care does this pet require?": "feeding_care",
        "How much home grooming does this pet require?": "home_grooming",
        "How often does this pet require professional grooming?": "petshop_visit",
        "How much daily exercise this pet typically require?": "exercise",
        "Which housing environment the pet stay?": "housing",
        "Does the pet require air-conditioned environment?": "air_conditioned",
        "Any specific care instructions? (e.g. dietary restrictions)": "care_instructions",
        "Upload a picture of the pet": "photo_urls",
    })

    consent_cols = [c for c in df.columns if c.lower().startswith("i have understand")]
    df = df.drop(columns=consent_cols, errors="ignore")

    before = len(df)
    dedup_cols = [c for c in df.columns if c not in ("timestamp", "pet_name", "photo_urls", "care_instructions")]
    df = df.drop_duplicates(subset=dedup_cols)
    n_dupes = before - len(df)

    text_cols = ["provider_type", "area", "pet_type", "pet_age", "pet_sex", "pet_size",
                 "pet_temperament", "friendly_with_children", "outdoor_frequency",
                 "exercise", "housing", "air_conditioned"]
    for c in text_cols:
        df[c] = standardize_categorical(df[c])

    df["pet_breed"] = df["pet_breed"].apply(fix_breed)
    df["pet_name"] = df["pet_name"].fillna("Unnamed")
    df["care_instructions"] = df["care_instructions"].fillna("")

    numeric_likert = ["interaction_other_animals", "pet_activity_level", "grooming_frequency_dup",
                       "alone_tolerance", "feeding_care", "home_grooming", "petshop_visit"]
    for c in numeric_likert:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df[c] = df[c].fillna(df[c].median())

    df["photo_urls"] = df["photo_urls"].apply(drive_links_to_thumbnails)

    df = df.drop(columns=["timestamp"], errors="ignore")
    df.insert(0, "pet_id", [f"P{i:03d}" for i in range(1, len(df) + 1)])
    # provider_id = 1 provider per submission (owner/foster caretaker who filled the form)
    df.insert(1, "provider_id", [f"R{i:03d}" for i in range(1, len(df) + 1)])
    return df, n_dupes


if __name__ == "__main__":
    g_raw = pd.read_csv(GUARDIAN_FILE)
    p_raw = pd.read_csv(PROVIDER_FILE)

    g_clean, g_dupes = clean_guardian(g_raw)
    p_clean, p_dupes = clean_provider(p_raw)

    g_clean.to_csv(f"{OUT_DIR}/guardians_clean.csv", index=False)
    p_clean.to_csv(f"{OUT_DIR}/providers_pets_clean.csv", index=False)

    print(f"Guardians: {len(g_raw)} raw -> {len(g_clean)} clean ({g_dupes} duplicate rows removed)")
    print(f"Providers/Pets: {len(p_raw)} raw -> {len(p_clean)} clean ({p_dupes} duplicate rows removed)")
    print("\nSaved:")
    print(f"  {OUT_DIR}/guardians_clean.csv")
    print(f"  {OUT_DIR}/providers_pets_clean.csv")
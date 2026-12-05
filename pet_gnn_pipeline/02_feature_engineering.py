"""
Step 2 - Feature Engineering / Data Transformation
Encodes categorical survey answers into numeric feature vectors.

Design choice: Guardian PREFERENCE features and Pet ATTRIBUTE features are
encoded onto the *same* ordinal scales (e.g. same age-range ordering, same
size ordering, same temperament ordering) so that a guardian vector and a
pet vector live in a shared space and cosine similarity between them is a
meaningful compatibility score -- exactly what Chapter III's Cosine
Similarity Evaluation (Fig. 9) assumes.
"""
import numpy as np
import pandas as pd
import json

import pathlib
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = str(SCRIPT_DIR / "data")

# ---- Shared ordinal vocabularies (order encodes the scale 0.1 - 1 from Table 2/3) ----
AGE_ORDER = [
    "puppy/kitten (less than 5 months)",
    "5 months old - 8 months old",
    "8 months old - 1 year old",
    "1 year old - 5 years old",
    "5 years old above",
    "5 years old and above",  # guardian survey variant
]
SIZE_ORDER = [
    "tiny pet-size (20cm)",
    "lap pet-size (20cm - 35.5cm)",
    "average pet-size (35.5cm - 61cm)",
    "big pet-size (61cm and above)",
]
TEMPERAMENT_ORDER = [
    "low daily energy; content with minimal playtime",
    "low reaction to loud noises, children, or sudden movements",
    "prefers quiet environments, warms up slowly to strangers",
    "follows owner room to room; dislikes being alone",
    "approaches strangers willingly, rarely shows aggression",
    "alerts owner to strangers; territorial of home space",
    "needs 1–2+ hours of active play or stimulation daily",
]
EXERCISE_ORDER = [
    "less than 30 minutes", "less than 30 mins",
    "30 minutes to 1 hour",
    "1 to 2 hours", "1 - 2 hours",
    "more than 2 hours",
]
HOUSING_ORDER = [
    "indoor ( apartment/condo/house with no open space)",
    "indoor (apartment/condo/house with no open space)",
    "outdoor (house with open space)",
]
PET_PLACE_ORDER = ["indoor", "both", "outdoor"]

# ---- Breed vocabulary (nominal, not ordinal -> one-hot, not scale_encode) ----
# Top breeds by combined guardian-preference + pet-attribute frequency across
# the survey data, + "other" bucket for anything outside the top set.
# "No Preference" / "Any Breed" guardian answers map to the ALL-ZERO vector
# (fires no bucket at all) so they neither reward nor penalize any pet's
# breed -- a true "doesn't care" signal, instead of being forced into
# "other" where they'd incorrectly match every non-top-15 breed pet.
BREED_VOCAB = [
    "aspin", "puspin", "shih tzu", "pomeranian", "siamese",
    "golden retriever", "labrador", "domestic shorthair", "poodle", "persian",
    "chihuahua", "native", "american shorthair", "bearded dragon",
    "british shorthair",
]
BREED_NO_PREFERENCE = {"no preference", "any breed"}


def breed_vector(value):
    """(len(BREED_VOCAB) + 1)-dim one-hot: top breeds + 'other'. No-preference
    answers return an all-zero vector (see note above)."""
    vec = np.zeros(len(BREED_VOCAB) + 1, dtype=np.float32)
    if pd.isna(value):
        return vec
    v = str(value).strip().lower()
    if v in BREED_NO_PREFERENCE:
        return vec
    if v in BREED_VOCAB:
        vec[BREED_VOCAB.index(v)] = 1.0
    else:
        vec[-1] = 1.0  # "other" bucket
    return vec


def scale_encode(value, vocab, lo=0.1, hi=1.0):
    """Map a categorical value to a numeric position in [lo, hi] based on its
    rank within a de-duplicated ordering of vocab (handles alias entries that
    map to the same rank, e.g. two spellings of the same age bracket)."""
    if pd.isna(value):
        return (lo + hi) / 2  # neutral fallback for missing data
    v = str(value).strip().lower()
    # collapse alias groups that represent the same rank
    order = []
    seen = set()
    for item in vocab:
        key = item
        if key not in seen:
            order.append(key)
            seen.add(key)
    if v not in order:
        return (lo + hi) / 2
    # rank among *distinct semantic* steps: alias entries with identical meaning
    # share the same step index (defined by grouping below)
    return _rank_lookup(v, vocab, lo, hi)


def _build_groups(vocab_groups):
    """vocab_groups: list of lists, each inner list = aliases for one rank."""
    lookup = {}
    n = len(vocab_groups)
    for i, group in enumerate(vocab_groups):
        val = 0.1 + (i / max(n - 1, 1)) * 0.9
        for alias in group:
            lookup[alias] = round(val, 3)
    return lookup

AGE_GROUPS = [
    ["puppy/kitten (less than 5 months)"],
    ["5 months old - 8 months old"],
    ["8 months old - 1 year old"],
    ["1 year old - 5 years old"],
    ["5 years old above", "5 years old and above"],
]
SIZE_GROUPS = [
    ["tiny pet-size (20cm)"],
    ["lap pet-size (20cm - 35.5cm)", "lap pet-size ( 20cm - 35.5cm)"],
    ["average pet-size (35.5cm - 61cm)"],
    ["big pet-size (61cm and above)"],
]
TEMPERAMENT_GROUPS = [[t] for t in TEMPERAMENT_ORDER]
EXERCISE_GROUPS = [
    ["less than 30 minutes", "less than 30 mins"],
    ["30 minutes to 1 hour"],
    ["1 to 2 hours", "1 - 2 hours"],
    ["more than 2 hours"],
]
HOUSING_GROUPS = [
    ["indoor ( apartment/condo/house with no open space)", "indoor (apartment/condo/house with no open space)"],
    ["outdoor (house with open space)"],
]
PET_PLACE_GROUPS = [["indoor"], ["both"], ["outdoor"]]

AGE_LOOKUP = _build_groups(AGE_GROUPS)
SIZE_LOOKUP = _build_groups(SIZE_GROUPS)
TEMPERAMENT_LOOKUP = _build_groups(TEMPERAMENT_GROUPS)
EXERCISE_LOOKUP = _build_groups(EXERCISE_GROUPS)
HOUSING_LOOKUP = _build_groups(HOUSING_GROUPS)
PET_PLACE_LOOKUP = _build_groups(PET_PLACE_GROUPS)

# ---- Options of the redesigned preference form (added Dec 2026) -----------------------------
# These are ALIASES for the scale the trained model already knows. No existing value moves and
# the vector layout is unchanged, so graph.pt and the trained model stay valid (no retraining).
# Keys are lower case, because lookup() lower-cases what it is given.
_SIZE_TINY = SIZE_LOOKUP["tiny pet-size (20cm)"]
_SIZE_LAP = SIZE_LOOKUP["lap pet-size (20cm - 35.5cm)"]
_SIZE_AVERAGE = SIZE_LOOKUP["average pet-size (35.5cm - 61cm)"]
_SIZE_BIG = SIZE_LOOKUP["big pet-size (61cm and above)"]
SIZE_LOOKUP.update({
    "toy breed (26cm)": _SIZE_TINY,
    "small breed (27cm-40cm)": _SIZE_LAP,
    "medium breed (41cm-55cm)": _SIZE_AVERAGE,
    "large breed (56cm-70cm)": round((_SIZE_AVERAGE + _SIZE_BIG) / 2, 3),  # halfway average -> big
    "giant breed (71cm+)": _SIZE_BIG,
})
# "Medium-Large Breed" sits halfway between "Medium" (average) and "Large", on the same scale.
SIZE_LOOKUP["medium-large breed"] = round(
    (SIZE_LOOKUP["medium breed (41cm-55cm)"] + SIZE_LOOKUP["large breed (56cm-70cm)"]) / 2, 3)

# Age options of the redesigned form. "Less than 5 months old" is the youngest step. The form's
# last option merges two steps the model was trained on ("1 year - 5 years" and "5 years and
# above"), so it sits halfway between them.
_AGE_YOUNGEST = AGE_LOOKUP["puppy/kitten (less than 5 months)"]
_AGE_1_TO_5 = AGE_LOOKUP["1 year old - 5 years old"]
_AGE_5_PLUS = AGE_LOOKUP["5 years old above"]
AGE_LOOKUP.update({
    "less than 5 months old": _AGE_YOUNGEST,
    "1 year old - 5 years old and above": round((_AGE_1_TO_5 + _AGE_5_PLUS) / 2, 3),
})

# "30 minutes" sits halfway between "less than 30 minutes" and "30 minutes to 1 hour".
EXERCISE_LOOKUP["30 minutes"] = round(
    (EXERCISE_LOOKUP["less than 30 minutes"] + EXERCISE_LOOKUP["30 minutes to 1 hour"]) / 2, 3)


def _rank_lookup(v, vocab, lo, hi):
    return (lo + hi) / 2  # unused fallback, kept for API symmetry


def lookup(value, table, default=0.55):
    if pd.isna(value):
        return default
    return table.get(str(value).strip().lower(), default)


def binary(value, true_val):
    if pd.isna(value):
        return 0
    return 1 if str(value).strip().lower() == true_val.lower() else 0


def likert_to_unit(x, lo=1, hi=5):
    """Map a 1-5 Likert value onto 0.1-1 as in Table 2/3."""
    if pd.isna(x):
        x = (lo + hi) / 2
    x = float(x)
    return round(0.1 + (x - lo) / (hi - lo) * 0.9, 3)


# Species one-hot (bag-of-species so "Both" providers get partial credit on
# two species at once). Anything outside dog/cat/bird -> "other".
SPECIES = ["dog", "cat", "bird"]


def species_vector(value):
    v = "" if pd.isna(value) else str(value).strip().lower()
    vec = np.zeros(len(SPECIES) + 1, dtype=np.float32)  # + "other"
    if v == "both":
        vec[0] = 0.5  # dog
        vec[1] = 0.5  # cat
    elif v in SPECIES:
        vec[SPECIES.index(v)] = 1.0
    elif "bird" in v or "parakeet" in v or "parakett" in v:
        vec[2] = 1.0
    else:
        vec[3] = 1.0  # rabbit / reptile / capybara / native / unknown -> "other"
    return vec


# Shared raw feature vector (pre-bipolar): [species(4),  13 scalars:
#   age, size, temperament, exercise, housing, pet_place, activity_level,
#   air_conditioned, sex, travel_rate, home_grooming, petshop_visit,
#   meal_preparation,  breed one-hot (len(BREED_VOCAB)+1)]
# NOTE: sex / travel_rate / home_grooming / petshop_visit / meal_preparation
# and breed were added so the model incorporates the fuller feature set
# (previously travel_rate/home_grooming/petshop_visit/meal_preparation lived
# only in the non-comparable "aux" vector, and breed/sex weren't used at all).
SCALAR_NAMES = ["age", "size", "temperament", "exercise", "housing",
                "pet_place", "activity_level", "air_conditioned", "sex",
                "travel_rate", "home_grooming", "petshop_visit", "meal_preparation"]
BREED_NAMES = [f"breed_{b.replace(' ', '_')}" for b in BREED_VOCAB] + ["breed_other"]
FEATURE_NAMES = (["species_dog", "species_cat", "species_bird", "species_other"]
                  + SCALAR_NAMES + BREED_NAMES)


def bipolar(v):
    """Encode a scalar in [0,1] as [v, 1-v]. Makes 'both low' and 'both high'
    matches produce equally strong dot-product/cosine-similarity signal --
    without this, a raw scalar dot product rewards 'both values are large'
    far more than 'both values are close', even though closeness (not
    magnitude) is what the compatibility label actually measures."""
    return np.array([v, 1.0 - v], dtype=np.float32)


def guardian_feature_vector(row):
    """Bipolar-encoded shared feature vector actually fed to the GAT:
    4 species dims + 13*2=26 bipolar scalar dims + breed one-hot
    (len(BREED_VOCAB)+1 dims, NOT bipolar-expanded -- same treatment as
    species, since breed is nominal). Use guardian_feature_vector_raw() for
    the un-encoded version used by the rule-based compatibility label."""
    raw = guardian_feature_vector_raw(row)
    species = raw[:4]
    scalars = raw[4:4 + len(SCALAR_NAMES)]
    breed = raw[4 + len(SCALAR_NAMES):]
    scalars_bipolar = np.concatenate([bipolar(v) for v in scalars])
    return np.concatenate([species, scalars_bipolar, breed]).astype(np.float32)


def pet_feature_vector(row):
    raw = pet_feature_vector_raw(row)
    species = raw[:4]
    scalars = raw[4:4 + len(SCALAR_NAMES)]
    breed = raw[4 + len(SCALAR_NAMES):]
    scalars_bipolar = np.concatenate([bipolar(v) for v in scalars])
    return np.concatenate([species, scalars_bipolar, breed]).astype(np.float32)


def guardian_sex_value(value):
    """Guardian's preferred sex as a scalar: male=1, female=0, and 0.5 for
    "No Preference" (which bipolar-encodes to [0.5, 0.5], so it matches a male
    and a female pet equally). Every guardian in the training data answered
    Male or Female, so this only changes the encoding for NEW guardians who pick
    "No Preference" -- previously that was read as "Female"."""
    v = "" if pd.isna(value) else str(value).strip().lower()
    if v in ("no preference", "any", "either", "no preference "):
        return 0.5
    return 1.0 if v == "male" else 0.0


def guardian_feature_vector_raw(row):
    return np.concatenate([
        species_vector(row["pref_pet_type"]),
        np.array([
            lookup(row["pref_age"], AGE_LOOKUP),
            lookup(row["pref_size"], SIZE_LOOKUP),
            lookup(row["pref_temperament"], TEMPERAMENT_LOOKUP),
            lookup(row["exercise"], EXERCISE_LOOKUP),
            lookup(row["housing"], HOUSING_LOOKUP),
            lookup(row["pet_place"], PET_PLACE_LOOKUP),
            likert_to_unit(row["pref_activity_level"]),
            1.0 if binary(row["air_conditioned"], "yes") else 0.0,
            guardian_sex_value(row["pref_sex"]),
            likert_to_unit(row["travel_rate"]),
            likert_to_unit(row["home_grooming"]),
            likert_to_unit(row["petshop_visit"]),
            likert_to_unit(row["meal_preparation"]),
        ], dtype=np.float32),
        breed_vector(row["pref_breed"]),
    ]).astype(np.float32)


def pet_feature_vector_raw(row):
    return np.concatenate([
        species_vector(row["pet_type"]),
        np.array([
            lookup(row["pet_age"], AGE_LOOKUP),
            lookup(row["pet_size"], SIZE_LOOKUP),
            lookup(row["pet_temperament"], TEMPERAMENT_LOOKUP),
            lookup(row["exercise"], EXERCISE_LOOKUP),
            lookup(row["housing"], HOUSING_LOOKUP),
            # pets don't have a "pet_place" field distinct from housing; reuse housing as proxy
            lookup(row["housing"], HOUSING_LOOKUP),
            likert_to_unit(row["pet_activity_level"]),
            1.0 if binary(row["air_conditioned"], "yes") else 0.0,
            1.0 if binary(row["pet_sex"], "male") else 0.0,
            # pets don't travel / prep their own meals -- use the closest real
            # signal in the pet survey: alone-tolerance for travel_rate
            # (a guardian who travels more needs a pet that tolerates being
            # alone well), feeding_care for meal_preparation.
            likert_to_unit(row["alone_tolerance"]),
            likert_to_unit(row["home_grooming"]),
            likert_to_unit(row["petshop_visit"]),
            likert_to_unit(row["feeding_care"]),
        ], dtype=np.float32),
        breed_vector(row["pet_breed"]),
    ]).astype(np.float32)


# Auxiliary (non-shared) features kept separately, useful for the model but not
# for the guardian<->pet cosine-similarity space.
# travel_rate/home_grooming/petshop_visit/meal_preparation (and their pet-side
# counterparts) moved INTO the shared comparable vector above, so they're no
# longer duplicated here.
def guardian_aux_vector(row):
    return np.array([
        1.0 if binary(row["prior_experience"], "yes") else 0.0,
        1.0 if binary(row["household_support"], "yes") else 0.0,
        1.0 if binary(row["has_children"], "yes") else 0.0,
        1.0 if binary(row["has_other_pets_household"], "yes") else 0.0,
    ], dtype=np.float32)


def pet_aux_vector(row):
    return np.array([
        1.0 if binary(row["friendly_with_children"], "yes") else 0.0,
        likert_to_unit(row["interaction_other_animals"]),
        likert_to_unit(row["grooming_frequency_dup"]),
        0.0,
    ], dtype=np.float32)


PROVIDER_TYPE_MAP = {"pet owner": 0.0, "foster caretaker": 0.5, "pet shop": 1.0}


def provider_feature_vector(row, reliability=8.0, response_rate=8.0):
    """Providers don't carry a track record yet (system not deployed), so
    reliability/response default to a neutral prior, matching Table 4's
    0-10 scale. These will be updated by the RL reward once real usage
    data (successful adoptions, user reports) is collected."""
    ptype = PROVIDER_TYPE_MAP.get(str(row["provider_type"]).strip().lower(), 0.0)
    return np.array([ptype, reliability, response_rate], dtype=np.float32)


if __name__ == "__main__":
    g = pd.read_csv(f"{DATA_DIR}/guardians_clean.csv")
    p = pd.read_csv(f"{DATA_DIR}/providers_pets_clean.csv")

    g_feats = np.stack([guardian_feature_vector(r) for _, r in g.iterrows()])
    g_feats_raw = np.stack([guardian_feature_vector_raw(r) for _, r in g.iterrows()])
    g_aux = np.stack([guardian_aux_vector(r) for _, r in g.iterrows()])
    p_feats = np.stack([pet_feature_vector(r) for _, r in p.iterrows()])
    p_feats_raw = np.stack([pet_feature_vector_raw(r) for _, r in p.iterrows()])
    p_aux = np.stack([pet_aux_vector(r) for _, r in p.iterrows()])
    r_feats = np.stack([provider_feature_vector(r) for _, r in p.iterrows()])

    np.savez(f"{DATA_DIR}/features.npz",
             guardian_shared=g_feats, guardian_shared_raw=g_feats_raw, guardian_aux=g_aux,
             pet_shared=p_feats, pet_shared_raw=p_feats_raw, pet_aux=p_aux,
             provider=r_feats,
             guardian_ids=g["guardian_id"].values,
             pet_ids=p["pet_id"].values,
             provider_ids=p["provider_id"].values)

    with open(f"{DATA_DIR}/feature_schema.json", "w") as f:
        json.dump({
            "shared_feature_names": FEATURE_NAMES,
            "breed_vocab": BREED_VOCAB,
            "guardian_shared_dim": g_feats.shape[1],
            "guardian_shared_raw_dim": g_feats_raw.shape[1],
            "guardian_aux_dim": g_aux.shape[1],
            "pet_shared_dim": p_feats.shape[1],
            "pet_shared_raw_dim": p_feats_raw.shape[1],
            "pet_aux_dim": p_aux.shape[1],
            "provider_dim": r_feats.shape[1],
        }, f, indent=2)

    print(f"Guardian shared (bipolar) features: {g_feats.shape}  raw: {g_feats_raw.shape}  aux: {g_aux.shape}")
    print(f"Pet shared (bipolar) features:      {p_feats.shape}  raw: {p_feats_raw.shape}  aux: {p_aux.shape}")
    print(f"Provider features:        {r_feats.shape}")
    print(f"\nSample guardian bipolar vector: {g_feats[0]}")
    print(f"Sample guardian raw vector:     {g_feats_raw[0]}")
    print(f"\nSaved -> {DATA_DIR}/features.npz, {DATA_DIR}/feature_schema.json")
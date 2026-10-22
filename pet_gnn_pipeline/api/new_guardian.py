"""
Encodes a NEW person's answers (from the website's preference form) into the
exact feature vector the trained model expects, so the model can score them
even though they weren't one of the survey guardians it was trained on.

It reuses the pipeline's own encoder (02_feature_engineering.py) instead of
copying its logic, so a person who answers like survey guardian G123 gets the
same vector G123 got during training. The only job of this file is translating
the form's answers into the encoder's vocabulary, and refusing -- loudly --
anything it can't translate, because an unrecognised answer would otherwise
silently turn into a "middle of the scale" value and have no effect.
"""
import importlib.util
import pathlib
import re
from dataclasses import dataclass

import numpy as np

PIPELINE_DIR = pathlib.Path(__file__).resolve().parent.parent


def _load_encoder():
    spec = importlib.util.spec_from_file_location(
        "feature_engineering", PIPELINE_DIR / "02_feature_engineering.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fe = _load_encoder()


class AnswerError(ValueError):
    """An answer the encoder can't understand (wrong wording, out of range...)."""

    def __init__(self, field, message):
        super().__init__(f"{field}: {message}")
        self.field = field
        self.message = message


class PetTypeRequired(Exception):
    """Species is the strongest signal; without it we can't personalise."""


class UnsupportedPetType(Exception):
    """The person wants a type of animal that isn't in the catalogue at all."""

    def __init__(self, label):
        super().__init__(label)
        self.label = label


# ---------------------------------------------------------------------------
# Wording helpers
# ---------------------------------------------------------------------------

def _squash(text):
    """Case-, spacing- and dash-insensitive form, so the form's "1-2+ hours"
    matches the dataset's "1–2+ hours" (long dash)."""
    t = str(text).lower().replace("\u2013", "-").replace("\u2014", "-")
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"\(\s+", "(", t)
    t = re.sub(r"\s+\)", ")", t)
    return re.sub(r"\s*-\s*", "-", t)


def _blank(value):
    return value is None or (isinstance(value, str) and not value.strip())


# form field -> (column the encoder reads, the encoder's lookup table)
CHOICE_FIELDS = {
    "ageRangePreference": ("pref_age", fe.AGE_LOOKUP),
    "petSizePreference": ("pref_size", fe.SIZE_LOOKUP),
    "temperamentPreference": ("pref_temperament", fe.TEMPERAMENT_LOOKUP),
    "dailyExerciseTime": ("exercise", fe.EXERCISE_LOOKUP),
    "housingType": ("housing", fe.HOUSING_LOOKUP),
    "petPrimaryStay": ("pet_place", fe.PET_PLACE_LOOKUP),
}
YES_NO_FIELDS = {
    "priorPetExperience": "prior_experience",
    "hasOtherPets": "has_other_pets_household",
    "householdSupport": "household_support",
    "householdHasChildren": "has_children",
    "airConditioned": "air_conditioned",
}
SCALE_FIELDS = {  # 1-5 sliders
    "activityLevel": "pref_activity_level",
    "travelFrequency": "travel_rate",
    "homeGroomingWillingness": "home_grooming",
    "professionalGroomingWillingness": "petshop_visit",
    "feedingEffort": "meal_preparation",
}


def _choice(field, value, table):
    if _blank(value):
        return None  # left blank -> the encoder's neutral value
    wanted = _squash(value)
    for key in table:
        if _squash(key) == wanted:
            return key  # the exact spelling the encoder knows
    raise AnswerError(field, f"'{value}' isn't one of the options we recognise.")


def _yes_no(field, value):
    if _blank(value):
        return None
    if isinstance(value, bool):
        return "Yes" if value else "No"
    v = str(value).strip().lower()
    if v in ("yes", "no"):
        return v.capitalize()
    raise AnswerError(field, "must be Yes or No.")


def _scale(field, value):
    if _blank(value):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise AnswerError(field, "must be a number from 1 to 5.") from None
    if not 1 <= number <= 5:
        raise AnswerError(field, "must be between 1 and 5.")
    return number


def _sex(value):
    if _blank(value):
        return "No Preference"
    v = str(value).strip().lower()
    if v in ("male", "female"):
        return v.capitalize()
    if v in ("no preference", "any", "either"):
        return "No Preference"
    raise AnswerError("petSexPreference", "must be Male, Female or No Preference.")


def _breed(value):
    if _blank(value):
        return "No Preference"
    text = re.sub(r"\s+", " ", str(value)).strip()
    if len(text) > 80:
        raise AnswerError("breedPreference", "is too long.")
    return text


def _species(value):
    """Form's pet type -> the label the encoder understands. 'Dog'/'Cat'/'Bird'
    are catalogue species. "Native (Aspin / Puspin)" means local dogs AND cats,
    so it's encoded the same way the pipeline encodes a 'Both' listing
    (half dog, half cat). Rabbits, reptiles, capybaras and "Other" have no
    listings at all, so there's nothing to recommend."""
    if _blank(value):
        raise PetTypeRequired()
    v = _squash(value)
    if v == "dog":
        return "Dog"
    if v == "cat":
        return "Cat"
    if "bird" in v or "parak" in v:
        return "Bird"
    if v.startswith("native"):
        return "Both"
    if v in ("rabbit", "reptile", "reptiles", "repltiles", "capybara", "other"):
        raise UnsupportedPetType(str(value).strip())
    raise AnswerError("petType", f"'{value}' isn't one of the options we recognise.")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

@dataclass
class EncodedGuardian:
    vector: np.ndarray          # exactly what the model gets for a guardian node
    species_vector: np.ndarray  # dog / cat / bird / other weights, for the match-% pool
    pet_type: str               # normalised species label


def answers_to_row(answers):
    """Form answers (camelCase keys) -> a row using the cleaned-dataset column
    names the encoder reads. Raises AnswerError / PetTypeRequired / UnsupportedPetType."""
    row = {"pref_pet_type": _species(answers.get("petType"))}
    for field, (column, table) in CHOICE_FIELDS.items():
        row[column] = _choice(field, answers.get(field), table)
    for field, column in YES_NO_FIELDS.items():
        row[column] = _yes_no(field, answers.get(field))
    for field, column in SCALE_FIELDS.items():
        row[column] = _scale(field, answers.get(field))
    row["pref_sex"] = _sex(answers.get("petSexPreference"))
    row["pref_breed"] = _breed(answers.get("breedPreference"))
    return row


def encode_row(row):
    """Cleaned-dataset-style row -> the model's guardian input vector (shared + aux)."""
    shared = fe.guardian_feature_vector(row)
    aux = fe.guardian_aux_vector(row)
    return np.concatenate([shared, aux]).astype(np.float32)


def encode_answers(answers):
    row = answers_to_row(answers)
    return EncodedGuardian(
        vector=encode_row(row),
        species_vector=fe.species_vector(row["pref_pet_type"]),
        pet_type=row["pref_pet_type"],
    )


def species_pool_mask(pet_types, species_vector):
    """Which pets are of a species this person would consider (used so the
    match % is measured against relevant pets, not against e.g. birds for a
    dog-lover)."""
    matrix = np.vstack([fe.species_vector(t) for t in pet_types])
    return (matrix @ species_vector) > 0
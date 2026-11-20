"""
Inference API for the Pet Guardian <-> Pet recommender (deployment version, RGCN).

Loads the trained graph + model ONCE at startup, runs a single forward pass
to compute every guardian/pet embedding, and caches the resulting
compatibility score matrix in memory. Every request is then just an array
lookup + sort.

Local run:
    cd pet_gnn_pipeline/api
    uvicorn app:app --reload --port 8000

Environment variables (set these on Render):
    ALLOWED_ORIGINS      comma-separated list of website addresses allowed to
                         call this API, e.g. https://furpectmatch.vercel.app
    ENABLE_DEBUG_ROUTES  "1" turns on /guardians, /guardians/{id} and /verify.
                         Leave it unset in production: those routes expose
                         the survey guardians' profiles.
    MODEL_FILE           name of the model checkpoint inside the data/ folder.
                         Default: best_model_rgcn_tuned.pt (the tuned RGCN).
                         The old GAT checkpoint (best_model.pt) still loads.

Changes from the development version:
    1. CORS origins come from ALLOWED_ORIGINS (no more "*").
    2. The guardian-profile routes and /verify are off unless
       ENABLE_DEBUG_ROUTES=1.
    3. Group listings (pet_type "Both") are hidden from /pets and from the
       recommendations, because they are not in the Supabase pets table.
    4. The model is now the tuned RGCN (data/best_model_rgcn_tuned.pt). The
       checkpoint stores its own settings, so the right model is rebuilt from
       the file. Nothing about the responses changed, so the website needs no
       changes. /health now also reports which model is loaded.
"""
import os
import pathlib
import sys

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

# Make sure we can import model.py from the pipeline root regardless of cwd
API_DIR = pathlib.Path(__file__).resolve().parent
PIPELINE_DIR = API_DIR.parent
DATA_DIR = PIPELINE_DIR / "data"
sys.path.insert(0, str(PIPELINE_DIR))
sys.path.insert(0, str(API_DIR))

from model import PetGuardianGAT  # noqa: E402
from model_rgcn import PetGuardianRGCN  # noqa: E402
from new_guardian import (  # noqa: E402
    AnswerError,
    PetTypeRequired,
    UnsupportedPetType,
    encode_answers,
    species_pool_mask,
)

# ---------------------------------------------------------------------------
# Settings from environment variables
# ---------------------------------------------------------------------------
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS", "http://localhost:3000,http://localhost:5173"
    ).split(",")
    if origin.strip()
]
DEBUG_ROUTES = os.getenv("ENABLE_DEBUG_ROUTES", "0") == "1"
MODEL_FILE = os.getenv("MODEL_FILE", "best_model_rgcn_tuned.pt")

# Pet types that are not single animals and do not exist in the website's table
HIDDEN_PET_TYPES = {"Both"}

# Listings that are not domestic pets (compared in lower case)
HIDDEN_BREEDS = {"bearded dragon", "capybara"}

# A guardian may pick at most this many pet types
MAX_PET_TYPES = 2


def _is_hidden(row) -> bool:
    """True for listings the website should never show or recommend."""
    if str(row.get("pet_type", "")) in HIDDEN_PET_TYPES:
        return True
    return str(row.get("pet_breed", "")).strip().lower() in HIDDEN_BREEDS

app = FastAPI(title="Pet Guardian Recommender API (RGCN)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Load everything once at startup
# ---------------------------------------------------------------------------
_state = {}


def _build_model(ckpt):
    """Rebuilds the network a checkpoint was saved from, using the settings stored in the file.
    Older checkpoints (best_model.pt) have no 'kind' / 'config', so they load as the original GAT."""
    kind = str(ckpt.get("kind", "gat")).lower()
    cfg = ckpt.get("config") or {}
    in_dims = ckpt["in_dims"]
    if kind == "rgcn":
        model = PetGuardianRGCN(
            in_dims,
            hidden_dim=cfg.get("hidden", 64),
            out_dim=cfg.get("out_dim", 32),
            num_layers=cfg.get("layers", 2),
            dropout=cfg.get("dropout", 0.0),
        )
    elif kind == "gat":
        model = PetGuardianGAT(
            in_dims,
            hidden_dim=cfg.get("hidden", 64),
            out_dim=cfg.get("out_dim", 32),
            heads=4,
            num_layers=cfg.get("layers", 2),
            dropout=cfg.get("dropout", 0.1),
        )
    else:
        raise RuntimeError(f"Unknown model kind '{kind}' in {MODEL_FILE} (expected 'rgcn' or 'gat').")
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, kind


@app.on_event("startup")
def load_model_and_data():
    graph_obj = torch.load(DATA_DIR / "graph.pt", weights_only=False)
    data = graph_obj["data"]
    guardian_ids = list(graph_obj["guardian_ids"])
    pet_ids = list(graph_obj["pet_ids"])

    ckpt = torch.load(DATA_DIR / MODEL_FILE, map_location="cpu", weights_only=False)
    model, model_kind = _build_model(ckpt)

    x_dict = data.x_dict
    edge_index_dict = data.edge_index_dict
    edge_attr_dict = {("pet", "similar_to", "pet"): data["pet", "similar_to", "pet"].edge_attr}

    with torch.no_grad():
        h_dict = model(x_dict, edge_index_dict, edge_attr_dict)
        scores = model.compatibility_scores(h_dict["guardian"], h_dict["pet"]).numpy()

    guardians_df = pd.read_csv(DATA_DIR / "guardians_clean.csv")
    pets_df = pd.read_csv(DATA_DIR / "providers_pets_clean.csv")
    guardians_df["guardian_id"] = guardian_ids
    pets_df["pet_id"] = pet_ids

    _state["model"] = model
    _state["model_kind"] = model_kind
    _state["data"] = data
    _state["edge_attr_dict"] = edge_attr_dict
    _state["guardian_in_dim"] = int(data["guardian"].x.shape[1])
    _state["scores"] = scores  # shape (n_guardians, n_pets)
    _state["guardian_ids"] = guardian_ids
    _state["pet_ids"] = pet_ids
    _state["guardian_id_to_idx"] = {gid: i for i, gid in enumerate(guardian_ids)}
    _state["guardians_df"] = guardians_df
    _state["pets_df"] = pets_df
    print(
        f"[startup] Loaded {model_kind.upper()} model ({MODEL_FILE}) + graph. "
        f"{len(guardian_ids)} guardians, {len(pet_ids)} pets."
    )


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------
def _first_photo_url(raw):
    """photo_urls in the CSV is a ';'-joined string (see 01_clean_data.py's
    drive_links_to_thumbnails) or NaN for pets with no real photo -- every
    synthetic pet, and any real respondent who didn't upload one."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    first = str(raw).split(";")[0].strip()
    return first or None


EXTRA_PET_FIELDS = [
    "area", "provider_type", "pet_temperament", "friendly_with_children",
    "interaction_other_animals", "pet_activity_level", "alone_tolerance",
    "outdoor_frequency", "exercise", "housing", "care_instructions",
]


def _clean_value(v):
    """JSON-safe: NaN -> None, numpy ints -> int, everything else as-is."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    if hasattr(v, "item"):
        v = v.item()
    return v


def _extra_fields(row):
    return {f: _clean_value(row.get(f)) for f in EXTRA_PET_FIELDS}


class RecommendedPet(BaseModel):
    pet_id: str
    pet_name: str
    pet_type: str
    pet_breed: str
    pet_age: str
    pet_sex: str
    pet_size: str
    photo_url: str | None = None  # None for pets with no real uploaded photo
    area: str | None = None
    provider_type: str | None = None
    pet_temperament: str | None = None
    friendly_with_children: str | None = None
    interaction_other_animals: int | None = None
    pet_activity_level: int | None = None
    alone_tolerance: int | None = None
    outdoor_frequency: str | None = None
    exercise: str | None = None
    housing: str | None = None
    care_instructions: str | None = None
    score: float  # the model's raw compatibility score for this guardian-pet pair
    match_percent: float  # score min-max normalized against THIS guardian's pool of
    # considered species, so the UI shows a spread-out percentage instead of
    # raw scores, which can sit in a narrow band.


class RecommendResponse(BaseModel):
    guardian_id: str
    recommendations: list[RecommendedPet]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    return {
        "status": "ok",
        "guardians": len(_state["guardian_ids"]),
        "pets": len(_state["pet_ids"]),
        "model": _state.get("model_kind"),
    }


@app.get("/pets")
def list_pets():
    df = _state["pets_df"]
    df = df[~df["pet_type"].astype(str).isin(HIDDEN_PET_TYPES)]
    df = df[~df["pet_breed"].astype(str).str.strip().str.lower().isin(HIDDEN_BREEDS)]
    cols = [c for c in ["pet_id", "pet_name", "pet_type", "pet_breed", "pet_age", "pet_sex", "pet_size"] if c in df.columns]
    records = df[cols].to_dict(orient="records")
    for rec, (_, row) in zip(records, df.iterrows()):
        rec["photo_url"] = _first_photo_url(row.get("photo_urls"))
        rec.update(_extra_fields(row))
    return records


def _build_recommendations(scores, pool_mask, k):
    """Ranks pets by score and attaches a match percentage.

    The percentage is normalised against the subset of pets in `pool_mask`
    (pets of a species the person would consider), NOT the full catalogue,
    so cross-species outliers don't squash the relevant scores into an
    uninformative ~99-100% band. The percentage is RELATIVE: the best match
    in the pool is always 100%.
    """
    pool_scores = scores[pool_mask] if pool_mask is not None and pool_mask.any() else scores
    lo, hi = float(pool_scores.min()), float(pool_scores.max())
    score_range = hi - lo

    def to_match_percent(raw_score: float) -> float:
        if score_range < 1e-8:
            return 100.0
        pct = ((raw_score - lo) / score_range) * 100
        return round(max(0.0, min(100.0, pct)), 1)  # pets outside the pool get 0

    pets_df = _state["pets_df"]
    recs = []
    for p_idx in np.argsort(-scores):
        prow = pets_df.iloc[p_idx]
        if _is_hidden(prow):
            continue  # group listings and non-domestic animals are not recommendable
        recs.append(
            RecommendedPet(
                pet_id=str(prow.get("pet_id", "")),
                pet_name=str(prow.get("pet_name", "")),
                pet_type=str(prow.get("pet_type", "")),
                pet_breed=str(prow.get("pet_breed", "")),
                pet_age=str(prow.get("pet_age", "")),
                pet_sex=str(prow.get("pet_sex", "")),
                pet_size=str(prow.get("pet_size", "")),
                photo_url=_first_photo_url(prow.get("photo_urls")),
                **_extra_fields(prow),
                score=float(scores[p_idx]),
                match_percent=to_match_percent(float(scores[p_idx])),
            )
        )
        if len(recs) >= k:
            break
    return recs


@app.get("/recommend/{guardian_id}", response_model=RecommendResponse)
def recommend(guardian_id: str, k: int = 5):
    """Matches for one of the survey guardians the model was trained on."""
    idx_map = _state["guardian_id_to_idx"]
    if guardian_id not in idx_map:
        raise HTTPException(status_code=404, detail=f"Guardian '{guardian_id}' not found")
    if k < 1 or k > len(_state["pet_ids"]):
        raise HTTPException(status_code=400, detail=f"k must be between 1 and {len(_state['pet_ids'])}")

    g_idx = idx_map[guardian_id]
    scores = _state["scores"][g_idx]
    pref_species = str(_state["guardians_df"].iloc[g_idx].get("pref_pet_type", ""))
    pool_mask = (_state["pets_df"]["pet_type"].astype(str) == pref_species).to_numpy()
    return RecommendResponse(guardian_id=guardian_id, recommendations=_build_recommendations(scores, pool_mask, k))


# ---------------------------------------------------------------------------
# Matches for a NEW person (their answers from the website's preference form)
#
# Guardian nodes in the graph only connect to themselves, so a guardian's
# embedding depends only on their own feature vector. A new person can be
# scored the same way the survey guardians were: append them as one more
# guardian node (with its own self-loop edge) and run the same forward pass.
# (This is also exactly how the synthetic guardians were added when the RGCN
# was trained, so the model sees the same kind of input.)
# ---------------------------------------------------------------------------

def _score_new_guardian(vector):
    """Compatibility score against every pet for one guardian feature vector."""
    data = _state["data"]
    model = _state["model"]
    n = int(data["guardian"].x.shape[0])

    x_dict = dict(data.x_dict)
    x_dict["guardian"] = torch.cat(
        [x_dict["guardian"], torch.as_tensor(vector, dtype=torch.float32).unsqueeze(0)], dim=0
    )
    edge_index_dict = dict(data.edge_index_dict)
    self_edges = ("guardian", "self", "guardian")
    new_self_loop = torch.tensor([[n], [n]], dtype=edge_index_dict[self_edges].dtype)
    edge_index_dict[self_edges] = torch.cat([edge_index_dict[self_edges], new_self_loop], dim=1)

    with torch.no_grad():
        h_dict = model(x_dict, edge_index_dict, _state["edge_attr_dict"])
        scores = model.compatibility_scores(h_dict["guardian"][-1:], h_dict["pet"])
    return scores.numpy()[0]


class PreferenceAnswers(BaseModel):
    """The website's preference form. Every field is optional; blank answers
    count as 'no strong preference' -- except petType, which is required."""

    model_config = ConfigDict(extra="ignore")

    areaInMetroManila: str | None = None
    priorPetExperience: str | None = None
    hasOtherPets: str | None = None
    householdSupport: str | None = None
    householdHasChildren: str | None = None
    housingType: str | None = None
    airConditioned: str | None = None
    petType: str | None = None  # single type (older clients)
    petTypes: list[str] | None = None  # 1 to MAX_PET_TYPES types (checkbox)
    breedPreference: str | None = None
    breedPreferences: dict[str, str] | None = None  # a breed per chosen type, e.g. {"Dog": "Shih Tzu"}
    ageRangePreference: str | None = None
    petSizePreference: str | None = None
    petSexPreference: str | None = None
    temperamentPreference: str | None = None
    activityLevel: str | int | float | None = None
    travelFrequency: str | int | float | None = None
    homeGroomingWillingness: str | int | float | None = None
    professionalGroomingWillingness: str | int | float | None = None
    feedingEffort: str | int | float | None = None
    dailyExerciseTime: str | None = None
    petPrimaryStay: str | None = None


class PreferenceRecommendRequest(BaseModel):
    answers: PreferenceAnswers
    k: int = Field(default=6, ge=1, le=1000)


class PreferenceRecommendResponse(BaseModel):
    source: str = "preferences"
    pet_type: str | None = None
    message: str | None = None  # set when there is nothing to recommend, and why
    recommendations: list[RecommendedPet]


def _merge_round_robin(lists, k):
    """Alternate between the per-type lists so every chosen type is represented.
    Raw scores are not comparable across species, so we never sort them together."""
    merged, seen, i = [], set(), 0
    while len(merged) < k and any(i < len(lst) for lst in lists):
        for lst in lists:
            if i < len(lst) and lst[i].pet_id not in seen:
                merged.append(lst[i])
                seen.add(lst[i].pet_id)
                if len(merged) >= k:
                    break
        i += 1
    return merged


@app.post("/recommend/preferences", response_model=PreferenceRecommendResponse)
def recommend_for_preferences(request: PreferenceRecommendRequest):
    answers = request.answers.model_dump()

    # petTypes (a list) wins; petType (a single value) still works for older clients
    raw_types = answers.pop("petTypes", None) or ([answers.get("petType")] if answers.get("petType") else [])
    breeds = answers.pop("breedPreferences", None) or {}
    types = list(dict.fromkeys(t.strip() for t in raw_types if t and t.strip()))
    if not types:
        raise HTTPException(
            status_code=422,
            detail="Choose your preferred type of pet to get matches tailored to you.",
        )
    if len(types) > MAX_PET_TYPES:
        raise HTTPException(
            status_code=422,
            detail=f"Choose at most {MAX_PET_TYPES} types of pets.",
        )

    k = min(request.k, len(_state["pet_ids"]))
    expected = _state["guardian_in_dim"]
    per_type_lists, labels, notes = [], [], []

    for pet_type in types:
        try:
            per_type = {**answers, "petType": pet_type}
            if breeds or len(types) > 1:
                # each type gets its own breed; a type without one means "no preference"
                per_type["breedPreference"] = breeds.get(pet_type) or ""
            encoded = encode_answers(per_type)
        except PetTypeRequired:
            continue
        except UnsupportedPetType as unsupported:
            label = unsupported.label.strip()
            what = "that type of animal" if label.lower() == "other" else f"{label.lower()}s"
            notes.append(f"We don't have any listings for {what} yet.")
            continue
        except AnswerError as error:
            raise HTTPException(status_code=422, detail=f"{error.field}: {error.message}")

        if encoded.vector.shape[0] != expected:
            raise HTTPException(
                status_code=500,
                detail=(
                    f"Feature size mismatch (got {encoded.vector.shape[0]}, model expects {expected}). "
                    "Re-run 02_feature_engineering.py -> 03 -> 04 so the model matches the encoder."
                ),
            )

        scores = _score_new_guardian(encoded.vector)
        pool_mask = species_pool_mask(_state["pets_df"]["pet_type"].tolist(), encoded.species_vector)
        per_type_lists.append(_build_recommendations(scores, pool_mask, k))
        labels.append(encoded.pet_type)

    recommendations = _merge_round_robin(per_type_lists, k)
    message = " ".join(notes) if notes else None
    if not recommendations and not message:
        message = "There is nothing to recommend yet."
    return PreferenceRecommendResponse(
        pet_type=" + ".join(labels) if labels else ", ".join(types),
        recommendations=recommendations,
        message=message,
    )


# ---------------------------------------------------------------------------
# Debug routes: OFF by default. They expose the survey guardians' profiles,
# so only enable them locally (ENABLE_DEBUG_ROUTES=1), never in production.
# ---------------------------------------------------------------------------
if DEBUG_ROUTES:

    @app.get("/guardians")
    def list_guardians():
        df = _state["guardians_df"]
        cols = [c for c in ["guardian_id", "pref_pet_type", "pref_breed", "pref_age", "pref_temperament"] if c in df.columns]
        return df[cols].to_dict(orient="records")

    @app.get("/guardians/{guardian_id}")
    def get_guardian(guardian_id: str):
        df = _state["guardians_df"]
        row = df[df["guardian_id"] == guardian_id]
        if row.empty:
            raise HTTPException(status_code=404, detail=f"Guardian '{guardian_id}' not found")
        return row.iloc[0].to_dict()

    @app.get("/verify")
    def verify(n: int = 10):
        """Self-check for the new-person scoring path: re-scores existing survey
        guardians and compares with the scores computed at startup. "ok": true
        means the path works."""
        scores = _state["scores"]
        n = max(1, min(n, scores.shape[0]))
        indexes = np.linspace(0, scores.shape[0] - 1, n).astype(int)
        worst = 0.0
        for i in indexes:
            rescored = _score_new_guardian(_state["data"]["guardian"].x[i].numpy())
            worst = max(worst, float(np.abs(rescored - scores[i]).max()))
        return {"checked_guardians": int(len(indexes)), "max_abs_difference": worst, "ok": worst < 1e-4}
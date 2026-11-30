"""
Inference API for the Pet Guardian <-> Pet GAT recommender (deployment version).

Loads the trained graph + model ONCE at startup. The pets providers add on the
website live in Supabase, so the API also reads those (every few seconds, only
when something changed), adds them to the graph as extra pet nodes the same way
03_build_graph.py builds the pet nodes, and runs one forward pass. Every request
is then just an array lookup + sort on the cached score matrix.

Local run:
    cd pet_gnn_pipeline/api
    uvicorn app:app --reload --port 8000

Environment variables (set these on Render):
    ALLOWED_ORIGINS      comma-separated list of website addresses allowed to
                         call this API, e.g. https://furpectmatch.vercel.app
    SUPABASE_URL         your project URL, e.g. https://abcdxyz.supabase.co
    SUPABASE_KEY         key used to READ the Available provider pets. Try the
                         anon key first. If /health shows provider_pets = 0 even
                         though providers have Available pets, row-level security
                         is hiding them from the anon role: use the service_role
                         key instead. It stays on Render only (never in Vercel or
                         in the website code); this API only ever reads.
    MODEL_FILE           checkpoint in data/ to serve. Default best_model_rgcn_tuned.pt (the tuned RGCN
                         saved by tune_models.py); falls back to best_model.pt (the original GAT) if it
                         is missing. The checkpoint says which architecture it is (kind + config).
    HIDE_DATASET_PETS    "1" (default) = the survey dataset pets are never shown
                         or recommended, only the pets providers added.
                         "0" = they are recommended too (thesis demo mode; pair it
                         with SHOW_DATASET_PETS = true in GuardianDashboard.jsx).
    PETS_SYNC_SECONDS    how often (at most) to ask Supabase for changes. Default 5.
    ENABLE_DEBUG_ROUTES  "1" turns on /guardians, /guardians/{id}, /verify and
                         /debug/provider-pets. Leave it unset in production: those
                         routes expose the survey guardians' profiles.
"""
import os
import pathlib
import sys
import threading
import time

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
import provider_pets  # noqa: E402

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
HIDE_DATASET_PETS = os.getenv("HIDE_DATASET_PETS", "1") == "1"
MODEL_FILE = os.getenv("MODEL_FILE", "best_model_rgcn_tuned.pt")
SYNC_SECONDS = float(os.getenv("PETS_SYNC_SECONDS", "5"))

# Pet types that are not single animals and do not exist in the website's table
HIDDEN_PET_TYPES = {"Both"}

# Listings that are not domestic pets (compared in lower case)
HIDDEN_BREEDS = {"bearded dragon", "capybara"}

# A guardian may pick at most this many pet types
MAX_PET_TYPES = 2


def _is_hidden(row) -> bool:
    """True for listings the website should never show or recommend."""
    if HIDE_DATASET_PETS and row.get("_origin") == "dataset":
        return True
    if str(row.get("pet_type", "")) in HIDDEN_PET_TYPES:
        return True
    return str(row.get("pet_breed", "")).strip().lower() in HIDDEN_BREEDS

app = FastAPI(title="Pet Guardian GAT Recommender API")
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
_sync_lock = threading.Lock()


def _load_model():
    """Builds the model described by the checkpoint. Checkpoints saved by tune_models.py say
    which architecture they hold (kind) and its settings (config). The original best_model.pt
    has neither, so it is the GAT from the Step 5 script."""
    path = DATA_DIR / MODEL_FILE
    if not path.exists():
        print(f"[startup] {MODEL_FILE} not found, using best_model.pt (the original GAT)")
        path = DATA_DIR / "best_model.pt"
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    kind = ckpt.get("kind", "gat")
    cfg = ckpt.get("config", {})
    if kind == "rgcn":
        model = PetGuardianRGCN(
            ckpt["in_dims"], hidden_dim=cfg.get("hidden", 64), out_dim=cfg.get("out_dim", 32),
            num_layers=cfg.get("layers", 2), dropout=cfg.get("dropout", 0.0),
        )
    elif kind == "gat":
        model = PetGuardianGAT(
            ckpt["in_dims"], hidden_dim=cfg.get("hidden", 64), out_dim=cfg.get("out_dim", 32),
            heads=4, num_layers=cfg.get("layers", 2), dropout=cfg.get("dropout", 0.1),
        )
    else:
        raise RuntimeError(f"{path.name}: model kind '{kind}' is not supported by the API (use rgcn or gat)")
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"[startup] Serving the {kind.upper()} model from {path.name}")
    return model, kind


def _assemble_catalog(rows, signature):
    """Builds everything a request needs from the survey pets plus the given
    provider listings: node features, graph edges, and the guardian x pet score
    matrix. Returns one self-contained snapshot, so a request that is running
    while a refresh happens keeps a consistent view.

    With no provider listings this is exactly the graph the model was trained on.
    With some, it follows 03_build_graph.py: one provider node per pet (owns /
    owned_by edges) and the pet-to-pet "similar_to" edges (top-4 cosine
    neighbours) rebuilt over every pet."""
    data = _state["base_data"]
    model = _state["model"]
    pets_df = _state["base_pets_df"]
    pet_ids = list(_state["base_pet_ids"])

    x_dict = dict(data.x_dict)
    edge_index_dict = dict(data.edge_index_dict)
    edge_attr_dict = {("pet", "similar_to", "pet"): data["pet", "similar_to", "pet"].edge_attr}

    report = provider_pets.new_report()
    encoded = []
    for row in rows:
        try:
            encoded.append(provider_pets.encode_listing(row, report))
        except Exception as error:  # one bad listing must not take the others down
            print(f"[sync] skipped listing {row.get('id')}: {error}")

    if encoded:
        pet_dim = int(x_dict["pet"].shape[1])
        new_x = np.stack([item.x for item in encoded])
        if new_x.shape[1] != pet_dim:
            raise RuntimeError(
                f"Pet feature size mismatch (got {new_x.shape[1]}, model expects {pet_dim}). "
                "Re-run 02_feature_engineering.py -> 03 -> 04 so the model matches the encoder."
            )
        if int(x_dict["provider"].shape[0]) != int(x_dict["pet"].shape[0]):
            raise RuntimeError("Expected one provider node per pet in the trained graph.")

        x_pet = torch.cat([x_dict["pet"], torch.as_tensor(new_x, dtype=torch.float32)], dim=0)
        new_provider = np.stack([item.provider for item in encoded])
        x_provider = torch.cat([x_dict["provider"], torch.as_tensor(new_provider, dtype=torch.float32)], dim=0)
        x_dict["pet"], x_dict["provider"] = x_pet, x_provider

        # provider i owns pet i, exactly like 03_build_graph.py
        idx = np.arange(x_pet.shape[0])
        owns = torch.tensor(np.stack([idx, idx]), dtype=torch.long)
        edge_index_dict[("provider", "owns", "pet")] = owns
        edge_index_dict[("pet", "owned_by", "provider")] = owns.clone()

        # pet -> pet similarity, same function and k as when the graph was built
        feats = x_pet.numpy()
        aux = provider_pets.AUX_DIM
        sim_src, sim_dst, sim_w = provider_pets.graph_builder().build_pet_similarity_edges(
            feats[:, :-aux], feats[:, -aux:], k=provider_pets.SIMILAR_K
        )
        edge_index_dict[("pet", "similar_to", "pet")] = torch.tensor(
            np.stack([sim_src, sim_dst]), dtype=torch.long
        )
        edge_attr_dict[("pet", "similar_to", "pet")] = torch.tensor(sim_w, dtype=torch.float32).unsqueeze(-1)

        provider_df = pd.DataFrame([item.frame_row for item in encoded])
        pets_df = pd.concat([pets_df, provider_df], ignore_index=True)
        pet_ids += [item.frame_row["pet_id"] for item in encoded]

    with torch.no_grad():
        h_dict = model(x_dict, edge_index_dict, edge_attr_dict)
        scores = model.compatibility_scores(h_dict["guardian"], h_dict["pet"]).numpy()

    visible = np.array([not _is_hidden(row) for _, row in pets_df.iterrows()], dtype=bool)
    return {
        "x_dict": x_dict,
        "edge_index_dict": edge_index_dict,
        "edge_attr_dict": edge_attr_dict,
        "scores": scores,  # shape (n_guardians, n_pets)
        "pet_ids": pet_ids,
        "pets_df": pets_df,
        "visible": visible,
        "signature": signature,
        "provider_count": len(encoded),
        "report": {field: sorted(values) for field, values in report.items()},
    }


def refresh_catalog(force=False):
    """Asks Supabase for the Available provider pets (at most every
    PETS_SYNC_SECONDS) and rebuilds the catalog only when something changed.
    Never raises: if Supabase can't be reached, the last good catalog stays."""
    if not provider_pets.configured():
        _state["sync_status"] = "not configured"
        return
    if not force and time.time() - _state["last_sync"] < SYNC_SECONDS:
        return
    with _sync_lock:
        if not force and time.time() - _state["last_sync"] < SYNC_SECONDS:
            return  # another request just refreshed it
        _state["last_sync"] = time.time()  # also paces retries while Supabase is failing
        try:
            rows = provider_pets.fetch_available_provider_pets()
            signature = tuple(sorted((str(r["id"]), str(r.get("updated_at"))) for r in rows))
            if signature != _state["catalog"]["signature"]:
                _state["catalog"] = _assemble_catalog(rows, signature)
                cat = _state["catalog"]
                print(f"[sync] {cat['provider_count']} provider pets loaded.")
                if cat["report"]:
                    print(f"[sync] labels the encoder did not recognise (treated as unknown): {cat['report']}")
            _state["sync_status"] = "ok"
        except Exception as error:
            _state["sync_status"] = "error"
            print(f"[sync] could not refresh provider pets: {error}")


def _current_catalog():
    refresh_catalog()
    return _state["catalog"]


@app.on_event("startup")
def load_model_and_data():
    graph_obj = torch.load(DATA_DIR / "graph.pt", weights_only=False)
    data = graph_obj["data"]
    guardian_ids = list(graph_obj["guardian_ids"])
    pet_ids = list(graph_obj["pet_ids"])

    model, model_kind = _load_model()

    guardians_df = pd.read_csv(DATA_DIR / "guardians_clean.csv")
    pets_df = pd.read_csv(DATA_DIR / "providers_pets_clean.csv")
    guardians_df["guardian_id"] = guardian_ids
    pets_df["pet_id"] = pet_ids
    pets_df["_origin"] = "dataset"  # the pets the model was trained on

    _state["model"] = model
    _state["model_kind"] = model_kind
    _state["base_data"] = data
    _state["base_pets_df"] = pets_df
    _state["base_pet_ids"] = pet_ids
    _state["guardian_in_dim"] = int(data["guardian"].x.shape[1])
    _state["guardian_ids"] = guardian_ids
    _state["guardian_id_to_idx"] = {gid: i for i, gid in enumerate(guardian_ids)}
    _state["guardians_df"] = guardians_df
    _state["last_sync"] = 0.0
    _state["sync_status"] = "not configured"
    _state["catalog"] = _assemble_catalog([], ())  # the trained graph, as is
    refresh_catalog(force=True)  # then add whatever providers have listed
    cat = _state["catalog"]
    print(
        f"[startup] Loaded model + graph. {len(guardian_ids)} guardians, "
        f"{len(pet_ids)} dataset pets, {cat['provider_count']} provider pets."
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
    if isinstance(v, float) and v.is_integer():
        v = int(v)  # a whole-number column turns into floats once some rows are blank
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
    score: float  # raw cosine similarity from the model
    match_percent: float  # score min-max normalized against THIS guardian's pool of
    # considered species, so the UI shows a spread-out percentage instead of
    # raw cosine similarity, which saturates near 1.0.


class RecommendResponse(BaseModel):
    guardian_id: str
    recommendations: list[RecommendedPet]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    cat = _current_catalog()
    return {
        "status": "ok",
        "guardians": len(_state["guardian_ids"]),
        "pets": len(cat["pet_ids"]),
        "provider_pets": cat["provider_count"],
        "supabase": _state["sync_status"],  # ok | error | not configured
        "model": _state["model_kind"],
    }


@app.get("/pets")
def list_pets():
    """The survey dataset pets only (the provider pets come from Supabase directly)."""
    cat = _current_catalog()
    df = cat["pets_df"]
    df = df[df["_origin"] == "dataset"]
    if HIDE_DATASET_PETS:
        return []
    df = df[~df["pet_type"].astype(str).isin(HIDDEN_PET_TYPES)]
    df = df[~df["pet_breed"].astype(str).str.strip().str.lower().isin(HIDDEN_BREEDS)]
    cols = [c for c in ["pet_id", "pet_name", "pet_type", "pet_breed", "pet_age", "pet_sex", "pet_size"] if c in df.columns]
    records = df[cols].to_dict(orient="records")
    for rec, (_, row) in zip(records, df.iterrows()):
        rec["photo_url"] = _first_photo_url(row.get("photo_urls"))
        rec.update(_extra_fields(row))
    return records


def _build_recommendations(cat, scores, pool_mask, k):
    """Ranks pets by score and attaches a match percentage.

    The percentage is normalised against the subset of pets in `pool_mask`
    (pets of a species the person would consider) that the website can actually
    show, NOT the full catalogue, so cross-species outliers (and hidden dataset
    pets) don't squash the relevant scores into an uninformative band. The
    percentage is RELATIVE: the best match in the pool is always 100%.
    """
    visible = cat["visible"]
    pool = pool_mask & visible if pool_mask is not None else visible
    if not pool.any():
        pool = visible if visible.any() else np.ones_like(visible)
    pool_scores = scores[pool]
    lo, hi = float(pool_scores.min()), float(pool_scores.max())
    score_range = hi - lo

    def to_match_percent(raw_score: float) -> float:
        if score_range < 1e-8:
            return 100.0
        pct = ((raw_score - lo) / score_range) * 100
        return round(max(0.0, min(100.0, pct)), 1)  # pets outside the pool get 0

    pets_df = cat["pets_df"]
    recs = []
    for p_idx in np.argsort(-scores):
        if not visible[p_idx]:
            continue  # group listings, non-domestic animals and (optionally) dataset pets
        prow = pets_df.iloc[p_idx]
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
    cat = _current_catalog()
    idx_map = _state["guardian_id_to_idx"]
    if guardian_id not in idx_map:
        raise HTTPException(status_code=404, detail=f"Guardian '{guardian_id}' not found")
    if k < 1 or k > len(cat["pet_ids"]):
        raise HTTPException(status_code=400, detail=f"k must be between 1 and {len(cat['pet_ids'])}")

    g_idx = idx_map[guardian_id]
    scores = cat["scores"][g_idx]
    pref_species = str(_state["guardians_df"].iloc[g_idx].get("pref_pet_type", ""))
    pool_mask = (cat["pets_df"]["pet_type"].astype(str) == pref_species).to_numpy()
    return RecommendResponse(guardian_id=guardian_id, recommendations=_build_recommendations(cat, scores, pool_mask, k))


# ---------------------------------------------------------------------------
# Matches for a NEW person (their answers from the website's preference form)
#
# Guardian nodes in the graph only connect to themselves, so a guardian's
# embedding depends only on their own feature vector. A new person can be
# scored the same way the survey guardians were: append them as one more
# guardian node (with its own self-loop edge) and run the same forward pass.
# ---------------------------------------------------------------------------

def _score_new_guardian(cat, vector):
    """Cosine-similarity score against every pet for one guardian feature vector."""
    model = _state["model"]
    n = int(cat["x_dict"]["guardian"].shape[0])

    x_dict = dict(cat["x_dict"])
    x_dict["guardian"] = torch.cat(
        [x_dict["guardian"], torch.as_tensor(vector, dtype=torch.float32).unsqueeze(0)], dim=0
    )
    edge_index_dict = dict(cat["edge_index_dict"])
    self_edges = ("guardian", "self", "guardian")
    new_self_loop = torch.tensor([[n], [n]], dtype=edge_index_dict[self_edges].dtype)
    edge_index_dict[self_edges] = torch.cat([edge_index_dict[self_edges], new_self_loop], dim=1)

    with torch.no_grad():
        h_dict = model(x_dict, edge_index_dict, cat["edge_attr_dict"])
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
    cat = _current_catalog()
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

    k = min(request.k, len(cat["pet_ids"]))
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

        scores = _score_new_guardian(cat, encoded.vector)
        pool_mask = species_pool_mask(cat["pets_df"]["pet_type"].tolist(), encoded.species_vector)
        per_type_lists.append(_build_recommendations(cat, scores, pool_mask, k))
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
        guardians and compares with the scores computed when the catalog was built.
        "ok": true means the path works."""
        cat = _current_catalog()
        scores = cat["scores"]
        n = max(1, min(n, scores.shape[0]))
        indexes = np.linspace(0, scores.shape[0] - 1, n).astype(int)
        worst = 0.0
        for i in indexes:
            rescored = _score_new_guardian(cat, _state["base_data"]["guardian"].x[i].numpy())
            worst = max(worst, float(np.abs(rescored - scores[i]).max()))
        return {"checked_guardians": int(len(indexes)), "max_abs_difference": worst, "ok": worst < 1e-4}

    @app.get("/debug/provider-pets")
    def debug_provider_pets():
        """Which provider pets the API has loaded, and any labels from the website's
        form that the encoder did not recognise (those count as 'unknown')."""
        cat = _current_catalog()
        return {
            "supabase": _state["sync_status"],
            "provider_pets": cat["provider_count"],
            "ids": cat["pet_ids"][len(_state["base_pet_ids"]):],
            "unrecognised_labels": cat["report"],
        }
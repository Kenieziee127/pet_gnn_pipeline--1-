"""
Step 0 - Synthetic Data Augmentation

Generates additional survey respondents by SAMPLING FROM THE EMPIRICAL
DISTRIBUTIONS observed in your real 101 guardian / 39 provider responses --
not from arbitrary made-up categories. This means:
  - categorical answers (area, temperament, housing, etc.) are drawn with
    the same relative frequencies as your real respondents
  - Likert-scale answers (1-5) keep the same shape as your real answers
  - free-text breed fields are drawn from a realistic Metro-Manila breed
    pool, weighted toward what your real respondents actually wrote, with
    the same kind of casing/typo noise your real data has (so the cleaning
    step in 01_clean_data.py still has real work to do)

One deliberate deviation from pure real-distribution sampling: your real
39 providers skew heavily dog/cat (22/14) with only 1 bird and 0
rabbit/reptile/capybara, while several guardians *want* those species
(see README "Cold-Start Problem" note). I added a modest number of
bird/rabbit/reptile providers to the synthetic pool so the model has
something to learn for those guardians too -- clearly flagged in the
SPECIES_MIX constant below so you can tune or remove it.

Output: raw CSVs with the EXACT same column headers as your Google Forms
exports, saved under data/raw/. These flow straight into 01_clean_data.py
unmodified -- just point RAW_DIR/GUARDIAN_FILE/PROVIDER_FILE at them
(01_clean_data.py already defaults to the combined files if present).
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

import pathlib
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
RAW_DIR = str(SCRIPT_DIR / "raw_uploads")
OUT_DIR = str(SCRIPT_DIR / "data" / "raw")
import os
os.makedirs(OUT_DIR, exist_ok=True)

rng = np.random.default_rng(42)

GUARDIAN_FILE = f"{RAW_DIR}/_Pet_Guardian_Data_Collection_Survey__Responses__-_Form_Responses_1__1_.csv"
PROVIDER_FILE = f"{RAW_DIR}/Pet_Provider_Data_Collection_Survey__Responses__-_Form_Responses_1__1_.csv"

N_GUARDIANS = 500
N_PROVIDERS = 200


def empirical_sampler(series, n, smoothing=0.0):
    """Return n samples drawn with the same relative frequencies as `series`
    (dropping NaN). `smoothing` adds a little probability mass to rare
    categories so the synthetic pool isn't a carbon copy of the original 39/101."""
    counts = series.dropna().value_counts()
    probs = counts / counts.sum()
    if smoothing > 0:
        probs = probs + smoothing
        probs = probs / probs.sum()
    return rng.choice(probs.index.to_numpy(), size=n, p=probs.to_numpy())


def maybe_casing_noise(values, typo_rate=0.12):
    """Randomly re-case a fraction of entries to mimic real messy survey text
    (e.g. 'Shih Tzu' -> 'shih tzu' / 'SHIH TZU'), matching what's already in
    your real data (friendly/Friendly/FRIENDLY, Shih Tzu/Shih tzu, etc.)."""
    out = []
    for v in values:
        r = rng.random()
        if r < typo_rate / 2:
            out.append(str(v).lower())
        elif r < typo_rate:
            out.append(str(v).upper())
        else:
            out.append(v)
    return out


# --- Breed pools, weighted toward what real respondents actually wrote ---
DOG_BREEDS = (["Aspin"] * 6 + ["Shih Tzu"] * 5 + ["Pomeranian"] * 3 + ["Poodle"] * 2
              + ["Chihuahua"] * 2 + ["Golden Retriever"] * 2 + ["Labrador"] * 2
              + ["Siberian Husky"] + ["Corgi"] + ["French Bulldog"] + ["Beagle"]
              + ["Dachshund"] + ["German Shepherd"] + ["Toy Poodle"] + ["Any Breed"] * 6)
CAT_BREEDS = (["Puspin"] * 8 + ["Persian"] * 3 + ["Siamese"] * 3 + ["Domestic Shorthair"] * 3
              + ["British Shorthair"] * 2 + ["American Shorthair"] * 2 + ["Ragdoll"]
              + ["Maine Coon"] + ["Scottish Fold"] + ["Any Breed"] * 6)
BIRD_BREEDS = ["Budgerigar/Parakeet", "Cockatiel", "Lovebird", "Canary", "Any Breed"]
OTHER_BREEDS = ["Holland Lop (Rabbit)", "Netherland Dwarf (Rabbit)", "Bearded Dragon",
                 "Native", "Capybara", "Any Breed"]

GUARDIAN_BREED_NOISE = ["No Prefrence", "no preference", "Any", "ANY"]


def pick_breed(species, n):
    pool = {"Dog": DOG_BREEDS, "Cat": CAT_BREEDS, "Bird": BIRD_BREEDS, "Both": DOG_BREEDS + CAT_BREEDS}
    out = []
    for s in species:
        choices = pool.get(s, OTHER_BREEDS)
        out.append(rng.choice(choices))
    return out


PET_NAMES = ["Tele", "Fredrico", "Zeta", "Maine", "Ashie", "Pingping", "Buchi", "Orin",
             "Autumn", "Shadow", "Tom", "Aster", "Max", "Brownie", "Toby", "Blade", "Mengmeng",
             "Abra", "Panther", "Coco", "Milo", "Luna", "Bella", "Charlie", "Simba", "Nala",
             "Oreo", "Biscuit", "Mochi", "Kuro", "Snowy", "Ginger", "Rocky", "Daisy", "Peanut"]


def gen_guardians(real_df, n):
    ts0 = datetime(2026, 3, 1)
    rows = {}
    rows["Timestamp"] = [(ts0 + timedelta(minutes=int(x))).strftime("%m/%d/%Y %H:%M:%S")
                          for x in rng.integers(0, 60 * 24 * 60, n)]
    rows["I have understand and confirm that the information I will provide is accurate and based on my lifestyle and preferences in pet."] = ["Agree"] * n
    rows["In which area in Metro Manila do you live?"] = empirical_sampler(real_df["In which area in Metro Manila do you live?"], n)
    rows["Do you have a prior experience owning or caring for a pet?"] = empirical_sampler(real_df["Do you have a prior experience owning or caring for a pet?"], n)
    rows["Do you have other pets?"] = empirical_sampler(real_df["Do you have other pets?"], n)
    rows["Does anyone in your household support you on adopting a pet?"] = empirical_sampler(real_df["Does anyone in your household support you on adopting a pet?"], n)
    species = empirical_sampler(real_df["What type  of pet are you looking forward to adopt?"], n, smoothing=0.02)
    rows["What type  of pet are you looking forward to adopt?"] = species
    breed = pick_breed(species, n)
    # sprinkle in "No preference"-style noise like the real data has
    noise_mask = rng.random(n) < 0.15
    breed = [rng.choice(GUARDIAN_BREED_NOISE) if m else b for b, m in zip(breed, noise_mask)]
    rows["What breed do you prefer?"] = maybe_casing_noise(breed)
    rows["What age range do you prefer?"] = empirical_sampler(real_df["What age range do you prefer?"], n)
    rows["What specific pet-size do you prefer?"] = empirical_sampler(real_df["What specific pet-size do you prefer?"], n)
    rows["What sex of the pet do you prefer?"] = empirical_sampler(real_df["What sex of the pet do you prefer?"], n)
    rows["What is your preferred activity level of your pet"] = empirical_sampler(real_df["What is your preferred activity level of your pet"], n)
    rows["What temperament are you looking for in a pet?"] = empirical_sampler(real_df["What temperament are you looking for in a pet?"], n)
    children = empirical_sampler(real_df["Does your household have children living?"], n)
    miss_mask = rng.random(n) < 0.01
    rows["Does your household have children living?"] = [np.nan if m else c for c, m in zip(children, miss_mask)]
    rows["Does your household have other pets?"] = empirical_sampler(real_df["Does your household have other pets?"], n)
    rows["What type of housing environment do you live in?"] = empirical_sampler(real_df["What type of housing environment do you live in?"], n)
    rows["Is your household air-conditioned?"] = empirical_sampler(real_df["Is your household air-conditioned?"], n)
    rows["Do you travel a lot?"] = empirical_sampler(real_df["Do you travel a lot?"], n)
    rows["How willing are you to provide home grooming for your pet?"] = empirical_sampler(real_df["How willing are you to provide home grooming for your pet?"], n)
    rows["How willing are you to use pet grooming services from a pet shop or grooming center?"] = empirical_sampler(real_df["How willing are you to use pet grooming services from a pet shop or grooming center?"], n)
    meal = empirical_sampler(real_df["How much time and effort can you dedicate to feeding and meal preparation for your pet?"], n)
    rows["How much time and effort can you dedicate to feeding and meal preparation for your pet?"] = meal
    rows["How much daily exercise can you provide?"] = empirical_sampler(real_df["How much daily exercise can you provide?"], n)
    rows["Where will the pet primarily stay?"] = empirical_sampler(real_df["Where will the pet primarily stay?"], n)
    return pd.DataFrame(rows)


def gen_providers(real_df, n):
    ts0 = datetime(2026, 3, 1)
    rows = {}
    rows["Timestamp"] = [(ts0 + timedelta(minutes=int(x))).strftime("%m/%d/%Y %H:%M:%S")
                          for x in rng.integers(0, 60 * 24 * 60, n)]
    rows["I have understand and confirm that the information I will provide is accurate and I have experience in taking care of pets."] = ["Agree"] * n
    rows["What type of pet provider are you?"] = empirical_sampler(real_df["What type of pet provider are you?"], n, smoothing=0.05)
    rows["In which area in Metro Manila do you live?"] = empirical_sampler(real_df["In which area in Metro Manila do you live?"], n)

    # Deliberate species-mix widening -- see module docstring. Real ratio was
    # Dog 22 / Cat 14 / Both 2 / Bird 1 (0 rabbit/reptile/capybara). We keep
    # dog/cat dominant (matches reality) but add a modest bird/other slice so
    # guardians wanting those species aren't automatically unmatched.
    SPECIES_MIX = {"Dog": 0.48, "Cat": 0.32, "Both": 0.05, "Bird": 0.08, "Other": 0.07}
    species_pool = rng.choice(list(SPECIES_MIX.keys()), size=n, p=list(SPECIES_MIX.values()))
    # "Other" isn't a real form option -- map it to Bird for the form field
    # (species detail lives in the breed text, matching how your real form works)
    form_species = ["Bird" if s == "Other" else s for s in species_pool]
    rows["What is the type of pet are you taking care of?"] = form_species
    rows["What is the name of your pet?"] = rng.choice(PET_NAMES, size=n)
    rows["What is the age of your pet?"] = empirical_sampler(real_df["What is the age of your pet?"], n)
    breed = []
    for s_actual in species_pool:
        pool = {"Dog": DOG_BREEDS, "Cat": CAT_BREEDS, "Bird": BIRD_BREEDS,
                "Both": DOG_BREEDS + CAT_BREEDS, "Other": OTHER_BREEDS}[s_actual]
        breed.append(rng.choice(pool))
    rows["What is the breed of your pet?"] = maybe_casing_noise(breed)
    rows["What is the sex of your pet?"] = empirical_sampler(real_df["What is the sex of your pet?"], n)
    rows["What is the size of your pet?"] = empirical_sampler(real_df["What is the size of your pet?"], n)
    rows["How would you describe  your pet's over all temperament?"] = empirical_sampler(real_df["How would you describe  your pet's over all temperament?"], n)
    rows["Is your pet typically friendly with children?"] = empirical_sampler(real_df["Is your pet typically friendly with children?"], n)
    rows["How do you rate your pet interaction with other animals?"] = empirical_sampler(real_df["How do you rate your pet interaction with other animals?"], n)
    rows["What is your pet's activity level"] = empirical_sampler(real_df["What is your pet's activity level"], n)
    rows["How many times does the pet had outdoor activity/exercise?"] = empirical_sampler(real_df["How many times does the pet had outdoor activity/exercise?"], n)
    rows["How often does the pet require professional grooming?"] = empirical_sampler(real_df["How often does the pet require professional grooming?"], n)
    rows["How well can this pet adopt to being alone?"] = empirical_sampler(real_df["How well can this pet adopt to being alone?"], n)
    rows["How much feeding care does this pet require?"] = empirical_sampler(real_df["How much feeding care does this pet require?"], n)
    rows["How much home grooming does this pet require?"] = empirical_sampler(real_df["How much home grooming does this pet require?"], n)
    rows["How often does this pet require professional grooming?"] = empirical_sampler(real_df["How often does this pet require professional grooming?"], n)
    rows["How much daily exercise this pet typically require?"] = empirical_sampler(real_df["How much daily exercise this pet typically require?"], n)
    rows["Which housing environment the pet stay?"] = empirical_sampler(real_df["Which housing environment the pet stay?"], n)
    rows["Does the pet require air-conditioned environment?"] = empirical_sampler(real_df["Does the pet require air-conditioned environment?"], n)
    rows["Any specific care instructions? (e.g. dietary restrictions)"] = [""] * n
    rows["Upload a picture of the pet"] = [""] * n
    return pd.DataFrame(rows)


if __name__ == "__main__":
    g_real = pd.read_csv(GUARDIAN_FILE)
    p_real = pd.read_csv(PROVIDER_FILE)

    g_synth = gen_guardians(g_real, N_GUARDIANS)
    p_synth = gen_providers(p_real, N_PROVIDERS)

    g_synth = g_synth[g_real.columns]  # enforce identical column order
    p_synth = p_synth[p_real.columns]

    g_synth.to_csv(f"{OUT_DIR}/guardians_synthetic.csv", index=False)
    p_synth.to_csv(f"{OUT_DIR}/providers_synthetic.csv", index=False)

    g_combined = pd.concat([g_real, g_synth], ignore_index=True)
    p_combined = pd.concat([p_real, p_synth], ignore_index=True)
    g_combined.to_csv(f"{OUT_DIR}/guardians_combined.csv", index=False)
    p_combined.to_csv(f"{OUT_DIR}/providers_combined.csv", index=False)

    print(f"Synthetic guardians generated: {len(g_synth)}  (real: {len(g_real)}, combined: {len(g_combined)})")
    print(f"Synthetic providers generated: {len(p_synth)}  (real: {len(p_real)}, combined: {len(p_combined)})")
    print(f"\nSynthetic guardian species mix:\n{g_synth['What type  of pet are you looking forward to adopt?'].value_counts()}")
    print(f"\nSynthetic provider species mix:\n{p_synth['What is the type of pet are you taking care of?'].value_counts()}")
    print(f"\nSaved to {OUT_DIR}/:")
    print("  guardians_synthetic.csv, providers_synthetic.csv")
    print("  guardians_combined.csv, providers_combined.csv  <- use these for training")

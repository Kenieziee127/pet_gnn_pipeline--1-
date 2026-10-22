"""
Run from the pet_gnn_pipeline folder:  python baselines.py
Compares simple baselines with the GAT using the SAME relevance criteria as
05_evaluate.py (relevant = top-5 of the rule-based compatibility matrix).
Reads files only. Does not retrain or overwrite anything.
"""
import numpy as np
import pandas as pd
import torch
from model import PetGuardianGAT

DATA_DIR = "data"
K = 5
rng = np.random.default_rng(42)

obj = torch.load(f"{DATA_DIR}/graph.pt", weights_only=False)
data, compat = obj["data"], obj["compat"]
n_g, n_p = compat.shape
true_top = [set(np.argsort(-compat[g])[:K].tolist()) for g in range(n_g)]
true_first = [int(np.argmax(compat[g])) for g in range(n_g)]


def evaluate(score_matrix):
    prec, top1 = [], []
    for g in range(n_g):
        pred = np.argsort(-score_matrix[g], kind="stable")
        prec.append(len(set(pred[:K].tolist()) & true_top[g]) / K)
        top1.append(1 if pred[0] == true_first[g] else 0)
    return float(np.mean(prec)), float(np.mean(top1))


results = {}

# 1. Random ranking (average of 50 random runs)
runs = [evaluate(rng.random((n_g, n_p))) for _ in range(50)]
results["Random ranking (mean of 50 runs)"] = tuple(np.mean(runs, axis=0))

# 2. Species-only: pets of the preferred species first, random order inside
guardians = pd.read_csv(f"{DATA_DIR}/guardians_clean.csv")
pets = pd.read_csv(f"{DATA_DIR}/providers_pets_clean.csv")
pet_type = pets["pet_type"].astype(str).str.strip().values
pref = guardians["pref_pet_type"].astype(str).str.strip().values
species_scores = np.zeros((n_g, n_p))
for g in range(n_g):
    match = (pet_type == pref[g]).astype(float)
    if match.sum() == 0:        # "No preference" or unknown value: no species filter
        match = np.ones(n_p)
    species_scores[g] = match + rng.random(n_p) * 0.01   # random tie-break
results["Species-only (random within species)"] = evaluate(species_scores)

# 3. Feature cosine similarity, no graph and no learning
z = np.load(f"{DATA_DIR}/features.npz", allow_pickle=True)
G, P = z["guardian_shared"].astype(float), z["pet_shared"].astype(float)
G = G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-9)
P = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-9)
results["Feature cosine (no graph, no training)"] = evaluate(G @ P.T)

# 4. The trained GAT
ckpt = torch.load(f"{DATA_DIR}/best_model.pt", weights_only=False)
model = PetGuardianGAT(ckpt["in_dims"], hidden_dim=64, out_dim=32, heads=4, num_layers=2, dropout=0.1)
model.load_state_dict(ckpt["model_state"])
model.eval()
edge_attr_dict = {("pet", "similar_to", "pet"): data["pet", "similar_to", "pet"].edge_attr}
with torch.no_grad():
    h = model(data.x_dict, data.edge_index_dict, edge_attr_dict)
    gat_scores = model.compatibility_scores(h["guardian"], h["pet"]).numpy()
results["Trained GAT"] = evaluate(gat_scores)

print("=" * 70)
print(f"{'Method':45s} {'Precision@5':>12s} {'Top-1 match':>12s}")
print("=" * 70)
for name, (p, t) in results.items():
    print(f"{name:45s} {p:12.3f} {t:12.3f}")
print("=" * 70)
print("Relevant = top-5 of the rule-based compatibility ranking (same for all rows).")
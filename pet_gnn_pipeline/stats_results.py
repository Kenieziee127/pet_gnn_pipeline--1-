"""
Run from the pet_gnn_pipeline folder:  python stats_results.py
Needs scipy:  pip install scipy
Reads data/graph.pt and data/best_model.pt. It does NOT retrain or overwrite anything.
"""
import numpy as np
import torch
from scipy import stats
from model import PetGuardianGAT

DATA_DIR = "data"
K = 5

obj = torch.load(f"{DATA_DIR}/graph.pt", weights_only=False)
data, compat = obj["data"], obj["compat"]

ckpt = torch.load(f"{DATA_DIR}/best_model.pt", weights_only=False)
model = PetGuardianGAT(ckpt["in_dims"], hidden_dim=64, out_dim=32, heads=4, num_layers=2, dropout=0.1)
model.load_state_dict(ckpt["model_state"])
model.eval()

edge_attr_dict = {("pet", "similar_to", "pet"): data["pet", "similar_to", "pet"].edge_attr}
with torch.no_grad():
    h = model(data.x_dict, data.edge_index_dict, edge_attr_dict)
    scores = model.compatibility_scores(h["guardian"], h["pet"]).numpy()

n_g, n_p = scores.shape
prec, top1 = [], []
for g in range(n_g):
    pred = np.argsort(-scores[g])
    true = np.argsort(-compat[g])
    hits = len(set(pred[:K].tolist()) & set(true[:K].tolist()))
    prec.append(hits / K)
    top1.append(1 if pred[0] == true[0] else 0)
prec, top1 = np.array(prec), np.array(top1)

random_prec = K / n_p      # expected Precision@K for a random ranking
random_top1 = 1 / n_p      # expected top-1 match for a random ranking

mean, sd = prec.mean(), prec.std(ddof=1)
se = sd / np.sqrt(n_g)
t_crit = stats.t.ppf(0.975, n_g - 1)
ci = (mean - t_crit * se, mean + t_crit * se)

print("=" * 60)
print(f"Guardians (n): {n_g}   Pets: {n_p}   K: {K}")
print(f"Precision@{K}: mean {mean:.3f}, SD {sd:.3f}, 95% CI [{ci[0]:.3f}, {ci[1]:.3f}]")

t_stat, p_val = stats.ttest_1samp(prec, random_prec)
d = (mean - random_prec) / sd
print(f"\nOne-sample t-test vs random expectation ({random_prec:.4f}):")
print(f"  t({n_g - 1}) = {t_stat:.2f}, p = {p_val:.3g}, Cohen's d = {d:.2f}")

n_top1 = int(top1.sum())
b = stats.binomtest(n_top1, n_g, random_top1, alternative="greater")
print(f"\nTop-1 match: {n_top1}/{n_g} = {top1.mean():.3f}")
print(f"  Exact binomial test vs random ({random_top1:.4f}): p = {b.pvalue:.3g}")

print("\nNOTE: no held-out test set; guardians share the same pets and model,")
print("so observations are not fully independent. Report these as descriptive.")
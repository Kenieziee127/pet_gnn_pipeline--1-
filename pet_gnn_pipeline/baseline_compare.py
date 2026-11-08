"""
Run from the pet_gnn_pipeline folder:   python baseline_compare.py
Needs numpy, scipy and torch (your other scripts already use them).
It only READS data/graph.pt, data/best_model.pt and data/features.npz.
Nothing is retrained or overwritten; results are also saved to baseline_results.txt.

What it does
  Compares the trained GAT model with simple baselines on the SAME benchmark your
  other scripts use (the rule-based compatibility ranking stored as "compat" in graph.pt),
  with the same metric (Precision@5 and top-1 match rate per guardian).

  Baselines
    1. Random ranking                     -- a different random order for each guardian.
    2. Best fixed list (not personalised) -- every guardian gets the same 5 pets: the pets that
                                             most often appear in guardians' benchmark top 5.
                                             It uses the benchmark answers themselves, so it is
                                             a deliberately generous baseline for non-personalised
                                             methods.
    3. Plain feature similarity           -- cosine similarity between the guardian's and the pet's
                                             shared feature vectors (features.npz), i.e. matching
                                             WITHOUT the graph neural network.

  Test: for each baseline, a paired Wilcoxon signed-rank test on each guardian's Precision@5
  (model vs baseline), with the mean difference, a bootstrap 95% CI, the rank-biserial effect
  size, and p-values adjusted for the three comparisons (Bonferroni).
"""
import numpy as np
from scipy import stats

DATA_DIR = "data"
K = 5
SEED = 42
N_BOOT = 5000
OUT_FILE = "baseline_results.txt"


# ---------------------------------------------------------------------------
# Metrics (the same calls as stats_results.py, so the model's numbers match)
# ---------------------------------------------------------------------------
def per_guardian_metrics(score_matrix, compat):
    """Precision@K and top-1 match for every guardian, against the benchmark ranking."""
    n = score_matrix.shape[0]
    precision = np.zeros(n)
    top1 = np.zeros(n)
    for g in range(n):
        predicted = np.argsort(-score_matrix[g])
        truth = np.argsort(-compat[g])
        precision[g] = len(set(predicted[:K].tolist()) & set(truth[:K].tolist())) / K
        top1[g] = 1.0 if predicted[0] == truth[0] else 0.0
    return precision, top1


def fixed_list_scores(compat):
    """Score matrix that gives every guardian the same list: the pets most often in a benchmark top-K."""
    counts = np.zeros(compat.shape[1])
    for g in range(compat.shape[0]):
        for p in np.argsort(-compat[g])[:K]:
            counts[p] += 1
    return np.tile(counts, (compat.shape[0], 1))


def cosine_scores(guardian_features, pet_features):
    gn = guardian_features / (np.linalg.norm(guardian_features, axis=1, keepdims=True) + 1e-12)
    pn = pet_features / (np.linalg.norm(pet_features, axis=1, keepdims=True) + 1e-12)
    return gn @ pn.T


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def compare(model_precision, baseline_precision, rng):
    n = len(model_precision)
    diff = model_precision - baseline_precision
    boots = diff[rng.integers(0, n, size=(N_BOOT, n))].mean(axis=1)
    ci = np.percentile(boots, [2.5, 97.5])

    nonzero = diff[diff != 0]
    if len(nonzero) == 0:
        return diff.mean(), ci, 1.0, 0.0, 0
    p_value = stats.wilcoxon(model_precision, baseline_precision, zero_method="wilcox").pvalue
    ranks = stats.rankdata(np.abs(nonzero))
    rank_biserial = (ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / ranks.sum()
    return diff.mean(), ci, p_value, rank_biserial, len(nonzero)


def fmt_p(p):
    return "p < .001" if p < 0.001 else f"p = {p:.3f}"


def run(model_scores, compat, guardian_features, pet_features):
    rng = np.random.default_rng(SEED)
    n_g, n_p = compat.shape
    lines = []

    def log(text=""):
        print(text)
        lines.append(text)

    methods = {
        "GAT model": model_scores,
        "Random ranking": rng.random((n_g, n_p)),
        "Best fixed list (not personalised)": fixed_list_scores(compat),
        "Plain feature similarity (no GNN)": cosine_scores(guardian_features, pet_features),
    }
    results = {name: per_guardian_metrics(scores, compat) for name, scores in methods.items()}

    log("=" * 74)
    log(f"Guardians (n): {n_g}   Pets: {n_p}   K: {K}   benchmark: rule-based compatibility ranking")
    log("=" * 74)
    log(f"{'Method':38s} {'Precision@5 (M, SD)':22s} {'Top-1 match':12s}")
    for name, (prec, top1) in results.items():
        log(f"{name:38s} {prec.mean():.3f}, {prec.std(ddof=1):.3f}{'':8s} {top1.mean():.3f}")
    log(f"(expected for a random ranking: Precision@5 = {K / n_p:.3f}, top-1 = {1 / n_p:.4f})")

    model_prec = results["GAT model"][0]
    baselines = [name for name in methods if name != "GAT model"]
    raw = {name: compare(model_prec, results[name][0], rng) for name in baselines}

    log()
    log("Paired comparison on Precision@5 (model minus baseline), Wilcoxon signed-rank, two-sided")
    log(f"p-values adjusted for {len(baselines)} comparisons (Bonferroni)")
    log("-" * 74)
    for name in baselines:
        mean_diff, ci, p_value, r, n_nonzero = raw[name]
        adjusted = min(1.0, p_value * len(baselines))
        log(f"GAT model vs {name}")
        log(f"  mean difference = {mean_diff:+.3f}, 95% bootstrap CI [{ci[0]:+.3f}, {ci[1]:+.3f}]")
        log(f"  Wilcoxon: {fmt_p(p_value)} (adjusted: {fmt_p(adjusted)}), rank-biserial r = {r:+.2f}, "
            f"guardians whose scores differed = {n_nonzero}/{n_g}")
        if mean_diff > 0 and adjusted < 0.05:
            log("  -> the model is significantly better than this baseline")
        elif mean_diff < 0 and adjusted < 0.05:
            log("  -> the BASELINE is significantly better than the model")
        else:
            log("  -> no significant difference")
    log()
    log("NOTE: there is no held-out test set, and the same pets and model are shared by all guardians,")
    log("so the observations are not fully independent. Report the p-values as indicative.")
    return lines


# ---------------------------------------------------------------------------
# Loading your files
# ---------------------------------------------------------------------------
def load_everything():
    import torch
    from model import PetGuardianGAT

    obj = torch.load(f"{DATA_DIR}/graph.pt", weights_only=False)
    data, compat = obj["data"], np.asarray(obj["compat"])

    ckpt = torch.load(f"{DATA_DIR}/best_model.pt", weights_only=False)
    model = PetGuardianGAT(ckpt["in_dims"], hidden_dim=64, out_dim=32, heads=4, num_layers=2, dropout=0.1)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    edge_attr_dict = {("pet", "similar_to", "pet"): data["pet", "similar_to", "pet"].edge_attr}
    with torch.no_grad():
        h = model(data.x_dict, data.edge_index_dict, edge_attr_dict)
        model_scores = model.compatibility_scores(h["guardian"], h["pet"]).numpy()

    # Shared feature vectors, put in the same guardian / pet order as the graph.
    z = np.load(f"{DATA_DIR}/features.npz", allow_pickle=True)
    guardian_order = {str(g): i for i, g in enumerate(z["guardian_ids"])}
    pet_order = {str(p): i for i, p in enumerate(z["pet_ids"])}
    g_rows = [guardian_order[str(g)] for g in obj["guardian_ids"]]
    p_rows = [pet_order[str(p)] for p in obj["pet_ids"]]
    return model_scores, compat, z["guardian_shared"][g_rows], z["pet_shared"][p_rows]


def main():
    model_scores, compat, guardian_features, pet_features = load_everything()
    lines = run(model_scores, compat, guardian_features, pet_features)
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\nSaved to {OUT_FILE}")


if __name__ == "__main__":
    main()
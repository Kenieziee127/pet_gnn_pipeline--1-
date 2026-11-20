"""
Step 6b - Compare models with the Step 6 metrics (Precision@K, Recall@K, F1@K, Top-1)

Step 6 (06_evaluate.py) measures how many of the model's top-5 pets are in the
rule-based compatibility's top-5, for the saved GAT. This script prints the same
metrics for GAT, RGCN and the no-graph MLP, trained the same way (same recipe as
compare_models.py) and measured on guardians the model never trained on.

Also shown:
  * "tol" columns. The rule-based score has many near-ties (several pets are
    practically as compatible as the 5th-best one), so asking for the EXACT same
    5 pets is partly a coin flip. In the "tol" columns, a recommended pet counts
    as a hit if its rule-based score is within `tol` of the rule-based 5th-best
    pet's score. Same for Top-1 against the best pet.
  * a tie diagnostic: how many pets are within `tol` of the 5th-best pet.
  * the saved GAT (data/best_model.pt) measured exactly like Step 6, as a reference.
  * sample recommendations for a few test guardians, side by side.

Run from the pipeline folder (next to model.py, model_rgcn.py, compare_models.py, data/):
    python evaluate_models.py --quick     # 2 seeds x 60 epochs, to check it runs
    python evaluate_models.py             # 5 seeds x 800 epochs, listwise loss (default)
    python evaluate_models.py --loss bpr  # the original pairwise loss, for comparison

Training loss (--loss):
  bpr       the original pairwise loss on sampled (guardian, better pet, worse pet) triplets.
            It only ever sees pairs that differ by a clear margin, so it learns "roughly
            which pets are good" but is never asked to sort the best few pets correctly.
  listwise  for each training guardian, the model's scores over ALL pets are pushed toward
            the rule-based ranking (softmax cross-entropy). This is what Precision@K
            actually measures, so the model is trained on the same task it is tested on.
  mse       fit the cosine score directly to the rule-based compatibility value.
Epochs are picked on the validation guardians; results are on the untouched test guardians.

Results are saved to results/eval_topk_runs.csv and results/eval_topk_summary.csv.
"""
import argparse
import csv
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from model import PetGuardianGAT
from model_rgcn import PetGuardianRGCN
from compare_models import (
    DATA_DIR,
    RESULTS_DIR,
    PetGuardianMLP,
    count_params,
    make_split,
    match_hidden,
    ndcg_at_k,
    pairwise_acc,
)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def precision_recall_f1_at_k(pred_rank, true_top_k_set, k):
    """Copied unchanged from Step 6."""
    pred_top_k = set(pred_rank[:k])
    hits = len(pred_top_k & true_top_k_set)
    precision = hits / k
    recall = hits / len(true_top_k_set) if true_top_k_set else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def topk_metrics(scores, compat, guardians, k=5, tol=0.03):
    """Step 6's metrics for the given guardians, plus the tolerance versions."""
    scores = scores.numpy() if hasattr(scores, "numpy") else np.asarray(scores)
    P, R, F1, TOP1, P_TOL, TOP1_TOL = [], [], [], [], [], []
    for g in np.asarray(guardians):
        pred_rank = np.argsort(-scores[g])
        true_rank = np.argsort(-compat[g])
        true_top_k = set(true_rank[:k].tolist())
        p, r, f = precision_recall_f1_at_k(pred_rank.tolist(), true_top_k, k)
        P.append(p); R.append(r); F1.append(f)
        TOP1.append(1.0 if pred_rank[0] == true_rank[0] else 0.0)

        kth_best = compat[g, true_rank[k - 1]]
        P_TOL.append(float(np.mean(compat[g, pred_rank[:k]] >= kth_best - tol)))
        TOP1_TOL.append(1.0 if compat[g, pred_rank[0]] >= compat[g, true_rank[0]] - tol else 0.0)
    return {
        "precision": float(np.mean(P)), "recall": float(np.mean(R)), "f1": float(np.mean(F1)),
        "top1": float(np.mean(TOP1)),
        "precision_tol": float(np.mean(P_TOL)), "top1_tol": float(np.mean(TOP1_TOL)),
    }


def tie_diagnostic(compat, k=5, tol=0.03):
    """How many pets are (almost) as compatible as the rule-based k-th best one, and the
    best strict Precision@k an ideal model could expect when the rule-based ranking has
    exact ties (nobody can know which tied pets Step 6 happened to list first)."""
    kth = np.sort(compat, axis=1)[:, -k][:, None]
    within_tol = (compat >= kth - tol).sum(axis=1)
    tied = (np.abs(compat - kth) < 1e-6).sum(axis=1)
    above = (compat > kth + 1e-6).sum(axis=1)
    slots = k - above  # top-k places that go to the tied pets
    ceiling = (above + slots * slots / tied) / k
    return float(within_tol.mean()), float(np.median(within_tol)), float(tied.mean()), float(ceiling.mean())


# ---------------------------------------------------------------------------
# Training (same recipe as compare_models.py / the Step 5 script); returns the scores
# ---------------------------------------------------------------------------
def guardian_groups(n_g, seed):
    """The same 70/15/15 guardian split as make_split() in compare_models.py."""
    order = np.random.RandomState(seed).permutation(n_g)
    n_train, n_val = int(0.70 * n_g), int(0.15 * n_g)
    return order[:n_train], order[n_train:n_train + n_val], order[n_train + n_val:]


def precision_at_k_fast(scores, compat_t, guardians, k):
    """Vectorised Precision@k, used to pick the best epoch on the validation guardians."""
    pred = torch.topk(scores[guardians], k, dim=1).indices
    true = torch.topk(compat_t[guardians], k, dim=1).indices
    hits = (pred.unsqueeze(2) == true.unsqueeze(1)).any(dim=2).sum(dim=1).float()
    return (hits / k).mean().item()


def ranking_loss(kind, scores, compat_t, guardians, t_pred, t_true):
    """Losses that look at every pet for each guardian (not just sampled pairs)."""
    if kind == "mse":
        return F.mse_loss(scores[guardians], compat_t[guardians])
    logits = scores[guardians] / t_pred                      # the model's ranking
    target = F.softmax(compat_t[guardians] / t_true, dim=1)  # the rule-based ranking, sharpened
    return -(target * F.log_softmax(logits, dim=1)).sum(dim=1).mean()


def train_and_score(make_model, data, split, epochs, seed, loss_type="listwise", groups=None,
                    compat_t=None, k=5, t_pred=0.05, t_true=0.02,
                    lr=0.01, weight_decay=1e-5, temperature=0.05):
    torch.manual_seed(seed)
    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)

    x_dict = data.x_dict
    edge_index_dict = data.edge_index_dict
    edge_attr_dict = {("pet", "similar_to", "pet"): data["pet", "similar_to", "pet"].edge_attr}
    train, val = split["train"], split["val"]
    if loss_type != "bpr":
        train_g = torch.as_tensor(groups[0], dtype=torch.long)
        val_g = torch.as_tensor(groups[1], dtype=torch.long)

    best = {"val": -1.0, "epoch": 0, "state": None}
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        h = model(x_dict, edge_index_dict, edge_attr_dict)
        scores = model.compatibility_scores(h["guardian"], h["pet"])
        if loss_type == "bpr":
            pos = scores[train[:, 0], train[:, 1]]
            neg = scores[train[:, 0], train[:, 2]]
            loss = F.softplus(-(pos - neg) / temperature).mean()
        else:
            loss = ranking_loss(loss_type, scores, compat_t, train_g, t_pred, t_true)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            h = model(x_dict, edge_index_dict, edge_attr_dict)
            scores = model.compatibility_scores(h["guardian"], h["pet"])
            if loss_type == "bpr":
                val_score = pairwise_acc(scores, val)
            else:
                val_score = precision_at_k_fast(scores, compat_t, val_g, k)
        if val_score > best["val"]:
            best = {"val": val_score, "epoch": epoch,
                    "state": {name: v.detach().clone() for name, v in model.state_dict().items()}}

    model.load_state_dict(best["state"])
    model.eval()
    with torch.no_grad():
        h = model(x_dict, edge_index_dict, edge_attr_dict)
        scores = model.compatibility_scores(h["guardian"], h["pet"])
    return scores, count_params(model), best["epoch"]


def mean_std(values):
    values = np.array(values, dtype=float)
    return float(values.mean()), (float(values.std(ddof=1)) if len(values) > 1 else 0.0)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--tol", type=float, default=0.03,
                        help="rule-based score difference that counts as a near-tie")
    parser.add_argument("--samples", type=int, default=3, help="test guardians to show recommendations for")
    parser.add_argument("--loss", choices=["listwise", "bpr", "mse"], default="listwise",
                        help="training loss (see the notes at the top of this file)")
    parser.add_argument("--t-pred", type=float, default=0.05, help="listwise: temperature on the model's scores")
    parser.add_argument("--t-true", type=float, default=0.02,
                        help="listwise: temperature on the rule-based scores (smaller = focus on the very best pets)")
    parser.add_argument("--models", default="", help="comma-separated subset, e.g. GAT,RGCN-64")
    parser.add_argument("--quick", action="store_true", help="2 seeds x 60 epochs, just to check it runs")
    args = parser.parse_args()
    if args.quick:
        args.epochs, args.seeds = 60, 2
    k, tol = args.k, args.tol
    seeds = [42 + i for i in range(args.seeds)]

    obj = torch.load(DATA_DIR / "graph.pt", weights_only=False)
    data, compat = obj["data"], obj["compat"]
    guardian_ids, pet_ids = obj["guardian_ids"], obj["pet_ids"]
    compat_t = torch.as_tensor(compat, dtype=torch.float32)
    pet_species = data["pet"].x[:, :4].argmax(dim=1).numpy()
    n_g, n_p = compat.shape
    in_dims = {nt: int(data[nt].x.shape[1]) for nt in data.node_types}
    edge_attr_dict = {("pet", "similar_to", "pet"): data["pet", "similar_to", "pet"].edge_attr}

    gat = lambda: PetGuardianGAT(in_dims, hidden_dim=64, out_dim=32, heads=4, num_layers=2, dropout=0.1)
    target = count_params(gat())
    rgcn = lambda h: PetGuardianRGCN(in_dims, hidden_dim=h, out_dim=32, num_layers=2, dropout=0.1)
    mlp = lambda h: PetGuardianMLP(in_dims, hidden_dim=h, out_dim=32, dropout=0.1)
    rgcn_h, mlp_h = match_hidden(rgcn, target), match_hidden(mlp, target)
    models = {
        "GAT": gat,
        "RGCN-64": lambda: rgcn(64),
        f"RGCN-match (h={rgcn_h})": lambda: rgcn(rgcn_h),
        "MLP-64": lambda: mlp(64),
        f"MLP-match (h={mlp_h})": lambda: mlp(mlp_h),
    }
    if args.models:
        wanted = [m.strip() for m in args.models.split(",") if m.strip()]
        models = {n: f for n, f in models.items() if any(n.startswith(w) for w in wanted)}

    # ---- how hard is "match the rule-based top-k exactly"? ----------------------
    mean_pool, median_pool, mean_ties, ceiling = tie_diagnostic(compat, k, tol)
    print(f"{n_g} guardians x {n_p} pets | K={k} | epochs {args.epochs} | seeds {seeds} | loss {args.loss}")
    print(f"Near-ties in the rule-based ranking: on average {mean_pool:.1f} pets (median {median_pool:.0f}) are within "
          f"{tol} of the {k}th-best pet's score, and {mean_ties:.1f} have exactly the same score.")
    print(f"Because of the exact ties, even a perfect model cannot be expected to score above about "
          f"{ceiling:.3f} on strict Precision@{k} (it cannot know which tied pets Step 6 listed first).\n")

    # ---- train every model on the same splits and measure ---------------------------
    runs, sample_scores, sample_guardians = [], {}, None
    for seed in seeds:
        split = make_split(compat, pet_species, seed)
        test_g = split["test_guardians"].numpy()
        groups = guardian_groups(n_g, seed)
        assert set(groups[2].tolist()) == set(test_g.tolist()), "guardian split differs from compare_models.make_split"
        print(f"--- seed {seed}: measured on {len(test_g)} guardians the models never trained on")

        torch.manual_seed(seed)
        floor = topk_metrics(torch.rand(n_g, n_p), compat, test_g, k, tol)
        floor["ndcg10"] = ndcg_at_k(torch.rand(n_g, n_p), compat_t, split["test_guardians"])
        runs.append({"model": "Random", "seed": seed, "params": 0, **floor})

        for name, make in models.items():
            start = time.time()
            scores, params, best_epoch = train_and_score(
                make, data, split, args.epochs, seed, loss_type=args.loss, groups=groups,
                compat_t=compat_t, k=k, t_pred=args.t_pred, t_true=args.t_true)
            metrics = topk_metrics(scores, compat, test_g, k, tol)
            metrics["ndcg10"] = ndcg_at_k(scores, compat_t, split["test_guardians"])
            runs.append({"model": name, "seed": seed, "params": params, **metrics})
            print(f"  {name:<22} P@{k} {metrics['precision']:.3f} | top-1 {metrics['top1']:.3f} | "
                  f"P@{k} tol {metrics['precision_tol']:.3f} | top-1 tol {metrics['top1_tol']:.3f} "
                  f"| best epoch {best_epoch} | {time.time() - start:.0f}s")
            if seed == seeds[0]:
                sample_scores[name] = scores
        if seed == seeds[0]:
            sample_guardians = test_g[: args.samples]

    # ---- summary table -------------------------------------------------------------
    keys = ["precision", "top1", "precision_tol", "top1_tol", "ndcg10"]
    summary = []
    for name in ["Random"] + list(models):
        mine = [r for r in runs if r["model"] == name]
        row = {"model": name, "params": mine[0]["params"], "runs": len(mine)}
        for key in keys:
            row[key], row[key + "_std"] = mean_std([r[key] for r in mine])
        summary.append(row)

    header = (f"{'model':<22}{'params':>9}  {f'P@{k}=R@{k}=F1@{k}':>16}  {'Top-1':>13}  "
              f"{f'P@{k} (tol)':>14}  {'Top-1 (tol)':>14}  {'NDCG@10':>14}")
    print("\n" + "=" * len(header))
    print(f"Test guardians, K={k}, {args.loss} loss, mean +- std over {len(seeds)} seeds "
          f"(benchmark: rule-based compatibility ranking)")
    print("=" * len(header))
    print(header)
    for row in summary:
        print(f"{row['model']:<22}{row['params']:>9,}  "
              + "  ".join(f"{row[key]:>7.3f} +-{row[key + '_std']:.3f}" for key in keys))
    print(f"\nPrecision@{k}, Recall@{k} and F1@{k} are identical here because the rule-based top-{k} also has {k} pets.")
    print(f"'(tol)' = a recommended pet counts as a hit if its rule-based score is within {tol} of the "
          f"rule-based {k}th-best pet (Top-1: of the best pet).")
    print("A difference smaller than the +- values is not a real difference.")

    # ---- the saved GAT, measured exactly like Step 6 --------------------------------
    ckpt_path = DATA_DIR / "best_model.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, weights_only=False)
        saved = PetGuardianGAT(ckpt["in_dims"], hidden_dim=64, out_dim=32, heads=4, num_layers=2, dropout=0.1)
        saved.load_state_dict(ckpt["model_state"])
        saved.eval()
        with torch.no_grad():
            h = saved(data.x_dict, data.edge_index_dict, edge_attr_dict)
            saved_scores = saved.compatibility_scores(h["guardian"], h["pet"])
        ref = topk_metrics(saved_scores, compat, np.arange(n_g), k, tol)
        print(f"\nReference, Step 6 setup (saved GAT data/best_model.pt, ALL {n_g} guardians, trained 400 epochs):")
        print(f"  P@{k} {ref['precision']:.3f} | Top-1 {ref['top1']:.3f} | "
              f"P@{k} (tol) {ref['precision_tol']:.3f} | Top-1 (tol) {ref['top1_tol']:.3f}")
        print("  This is the 0.312 / 0.171 you saw before. It is a different setup (all guardians, "
              "fewer epochs), so compare the table above with it only loosely.")

    # ---- sample recommendations ------------------------------------------------------
    if args.samples > 0 and sample_guardians is not None and len(sample_scores) > 0:
        guardians_df = pd.read_csv(DATA_DIR / "guardians_clean.csv")
        pets_df = pd.read_csv(DATA_DIR / "providers_pets_clean.csv")
        print("\n" + "=" * 60)
        print(f"SAMPLE RECOMMENDATIONS (top-3, seed {seeds[0]} models, test guardians)")
        print("  * = also in the rule-based top-" + str(k))
        print("=" * 60)
        for g in sample_guardians.tolist():
            row = guardians_df.iloc[g]
            print(f"\nGuardian {guardian_ids[g]}  (wants: {row['pref_pet_type']}, {row['pref_breed']}, "
                  f"{row['pref_age']}, temperament pref: '{str(row['pref_temperament'])[:40]}...')")
            true_rank = np.argsort(-compat[g])
            true_set = set(true_rank[:k].tolist())
            print("  rule-based top-3:")
            for rank, p in enumerate(true_rank[:3], 1):
                prow = pets_df.iloc[p]
                print(f"    #{rank} {pet_ids[p]} - {prow['pet_name']} ({prow['pet_type']}, {prow['pet_breed']}, "
                      f"{prow['pet_age']})  compat={compat[g, p]:.3f}")
            for name, scores in sample_scores.items():
                picks = np.argsort(-scores[g].numpy())[:3]
                text = ", ".join(f"{pet_ids[p]} {pets_df.iloc[p]['pet_name']}{'*' if p in true_set else ''}" for p in picks)
                print(f"  {name:<22} {text}")

    RESULTS_DIR.mkdir(exist_ok=True)
    for filename, rows in (("eval_topk_runs.csv", runs), ("eval_topk_summary.csv", summary)):
        with open(RESULTS_DIR / filename, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            for row in rows:
                writer.writerow({key: (round(v, 4) if isinstance(v, float) else v) for key, v in row.items()})
    print(f"\nSaved -> {RESULTS_DIR / 'eval_topk_runs.csv'} and eval_topk_summary.csv")


if __name__ == "__main__":
    main()
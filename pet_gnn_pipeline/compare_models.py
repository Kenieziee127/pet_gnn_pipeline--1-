"""
Step 5b - Compare GNN architectures on the same data (GAT vs RGCN, plus baselines)

Trains every model with the SAME recipe as the training script (Step 5): same graph,
same weak-supervision labels (the rule-based compatibility matrix), same triplet
sampler, temperature-scaled BPR loss, Adam, cosine LR schedule, gradient clipping,
400 epochs and best-validation-epoch selection. Only the architecture changes.

Models compared
  GAT         your current model (model.py)
  RGCN-64     RGCN with the same hidden width as the GAT (about 1/3 of its parameters)
  RGCN-match  RGCN widened until it has about as many parameters as the GAT
  MLP-64      two-tower network with NO graph at all (does the graph help?)
  MLP-match   the same, widened to about the GAT's parameter count
  Random      random scores (the floor every model should beat)

Two things are stricter than the original training script, so the comparison holds up:
  1. The split is BY GUARDIAN: 70% of guardians train, 15% pick the best epoch,
     15% are only used for the final test. The test guardians are people the model
     never saw a label for, which is what happens when a new person registers.
  2. The reported numbers are on that untouched test set. (The original script
     reports the best validation accuracy, which was also used to pick the epoch,
     so it is slightly optimistic.)

Every model gets the same split and the same random seed for each run. Runs are
repeated over several seeds and reported as mean +- standard deviation.

Run from the pipeline folder (next to model.py, model_rgcn.py and data/):
    python compare_models.py --quick     # 2 seeds x 60 epochs, to check it works
    python compare_models.py             # 5 seeds x 400 epochs (the real run)

Results are also saved to results/model_comparison_runs.csv and
results/model_comparison_summary.csv.
"""
import argparse
import csv
import pathlib
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import PetGuardianGAT
from model_rgcn import PetGuardianRGCN

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
RESULTS_DIR = SCRIPT_DIR / "results"


# ---------------------------------------------------------------------------
# Data (same graph and labels as the training script)
# ---------------------------------------------------------------------------
def load_graph():
    obj = torch.load(DATA_DIR / "graph.pt", weights_only=False)
    return obj["data"], obj["compat"]


def sample_pairs(compat, pet_species=None, n_pairs=2000, margin_gap=0.15,
                 same_species_ratio=0.7, same_species_margin=0.06):
    """Copied unchanged from the training script: (guardian, better pet, worse pet)
    triplets where the heuristic compatibility differs by more than a margin.
    70% compare two pets of the same species (smaller margin), 30% any species."""
    n_g, n_p = compat.shape
    triplets = []
    tries = 0
    max_tries = n_pairs * 200
    while len(triplets) < n_pairs and tries < max_tries:
        tries += 1
        g = np.random.randint(n_g)
        want_same_species = pet_species is not None and np.random.random() < same_species_ratio
        i, j = np.random.randint(n_p), np.random.randint(n_p)
        if i == j:
            continue
        if want_same_species and pet_species[i] != pet_species[j]:
            continue
        margin = same_species_margin if (pet_species is not None and pet_species[i] == pet_species[j]) else margin_gap
        if compat[g, i] > compat[g, j] + margin:
            triplets.append((g, i, j))
        elif compat[g, j] > compat[g, i] + margin:
            triplets.append((g, j, i))
    return np.array(triplets)


def make_split(compat, pet_species, seed, per_guardian=15):
    """Splits the GUARDIANS 70/15/15 and samples triplets inside each group."""
    n_g = compat.shape[0]
    order = np.random.RandomState(seed).permutation(n_g)
    n_train, n_val = int(0.70 * n_g), int(0.15 * n_g)
    groups = {
        "train": order[:n_train],
        "val": order[n_train:n_train + n_val],
        "test": order[n_train + n_val:],
    }
    split = {}
    for offset, (name, guardians) in enumerate(groups.items()):
        np.random.seed(seed * 100 + offset)
        local = sample_pairs(compat[guardians], pet_species=pet_species,
                             n_pairs=max(500, len(guardians) * per_guardian))
        assert len(local) > 0, f"no triplets could be sampled for the {name} guardians"
        trip = np.stack([guardians[local[:, 0]], local[:, 1], local[:, 2]], axis=1)
        split[name] = torch.tensor(trip, dtype=torch.long)
    split["test_guardians"] = torch.tensor(groups["test"], dtype=torch.long)
    return split


# ---------------------------------------------------------------------------
# Baseline: a two-tower MLP that ignores the graph completely
# ---------------------------------------------------------------------------
class PetGuardianMLP(nn.Module):
    """Same inputs, same scorer, same depth as the GNNs, but no message passing.
    If this scores about the same as the GNNs, the graph is not what makes the model work."""

    def __init__(self, in_dims, hidden_dim=64, out_dim=32, dropout=0.1, **_ignored):
        super().__init__()
        self.dropout = dropout
        self.towers = nn.ModuleDict({
            nt: nn.Sequential(
                nn.Linear(in_dims[nt], hidden_dim), nn.ELU(), nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim), nn.ELU(), nn.Dropout(dropout),
                nn.Linear(hidden_dim, out_dim),
            )
            for nt in ("guardian", "pet")
        })

    def forward(self, x_dict, edge_index_dict=None, edge_attr_dict=None):
        out = {nt: self.towers[nt](x_dict[nt]) for nt in ("guardian", "pet")}
        return {nt: F.dropout(h, p=self.dropout, training=self.training) for nt, h in out.items()}

    @staticmethod
    def compatibility_scores(h_guardian, h_pet):
        return F.normalize(h_guardian, dim=-1) @ F.normalize(h_pet, dim=-1).t()


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def match_hidden(build, target):
    """The hidden width whose parameter count is closest to `target`."""
    best_h, best_gap = None, None
    for h in range(8, 401):
        gap = abs(count_params(build(h)) - target)
        if best_gap is None or gap < best_gap:
            best_h, best_gap = h, gap
    return best_h


# ---------------------------------------------------------------------------
# Metrics (all measured against the heuristic compatibility matrix)
# ---------------------------------------------------------------------------
def pairwise_acc(scores, trip, pet_species=None, same_species=False):
    """Share of triplets where the better pet gets the higher score (the original metric)."""
    if same_species:
        keep = pet_species[trip[:, 1].numpy()] == pet_species[trip[:, 2].numpy()]
        trip = trip[torch.as_tensor(keep)]
    if len(trip) == 0:
        return float("nan")
    return (scores[trip[:, 0], trip[:, 1]] > scores[trip[:, 0], trip[:, 2]]).float().mean().item()


def ndcg_at_k(scores, compat_t, guardians, k=10):
    """How good is the model's top-k for each guardian, with the heuristic
    compatibility as the gain (1.0 = the model's top-k is the heuristic's top-k)."""
    s, c = scores[guardians], compat_t[guardians]
    picked = torch.topk(s, k, dim=1).indices
    discount = 1.0 / torch.log2(torch.arange(2, k + 2, dtype=torch.float32))
    dcg = (torch.gather(c, 1, picked) * discount).sum(dim=1)
    ideal = (torch.topk(c, k, dim=1).values * discount).sum(dim=1)
    return (dcg / ideal.clamp_min(1e-8)).mean().item()


def evaluate(scores, trip, guardians, compat_t, pet_species):
    return {
        "pairwise_acc": pairwise_acc(scores, trip),
        "pairwise_acc_same_species": pairwise_acc(scores, trip, pet_species, same_species=True),
        "ndcg10": ndcg_at_k(scores, compat_t, guardians),
    }


# ---------------------------------------------------------------------------
# Training: the same recipe as the training script
# ---------------------------------------------------------------------------
def train_one(make_model, data, split, compat_t, pet_species, epochs, seed,
              lr=0.01, weight_decay=1e-5, temperature=0.05):
    torch.manual_seed(seed)
    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)

    x_dict = data.x_dict
    edge_index_dict = data.edge_index_dict
    edge_attr_dict = {("pet", "similar_to", "pet"): data["pet", "similar_to", "pet"].edge_attr}
    train, val = split["train"], split["val"]

    start = time.time()
    best = {"val": -1.0, "epoch": 0, "state": None}
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        h = model(x_dict, edge_index_dict, edge_attr_dict)
        scores = model.compatibility_scores(h["guardian"], h["pet"])
        pos = scores[train[:, 0], train[:, 1]]
        neg = scores[train[:, 0], train[:, 2]]
        loss = F.softplus(-(pos - neg) / temperature).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            h = model(x_dict, edge_index_dict, edge_attr_dict)
            scores = model.compatibility_scores(h["guardian"], h["pet"])
            val_acc = pairwise_acc(scores, val)
        if val_acc > best["val"]:
            best = {"val": val_acc, "epoch": epoch,
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}

    # Final test with the epoch that was best on the validation guardians
    model.load_state_dict(best["state"])
    model.eval()
    with torch.no_grad():
        h = model(x_dict, edge_index_dict, edge_attr_dict)
        scores = model.compatibility_scores(h["guardian"], h["pet"])
        test = evaluate(scores, split["test"], split["test_guardians"], compat_t, pet_species)
    return {**test, "best_val": best["val"], "best_epoch": best["epoch"],
            "params": count_params(model), "seconds": time.time() - start}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def mean_std(values):
    values = np.array(values, dtype=float)
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--seeds", type=int, default=5, help="number of runs per model (seeds 42, 43, ...)")
    parser.add_argument("--models", default="", help="comma-separated subset, e.g. GAT,RGCN-match")
    parser.add_argument("--quick", action="store_true", help="2 seeds x 60 epochs, just to check it runs")
    args = parser.parse_args()
    if args.quick:
        args.epochs, args.seeds = 60, 2
    seeds = [42 + i for i in range(args.seeds)]

    data, compat = load_graph()
    compat_t = torch.as_tensor(compat, dtype=torch.float32)
    pet_species = data["pet"].x[:, :4].argmax(dim=1).numpy()
    n_g, n_p = compat.shape
    in_dims = {nt: int(data[nt].x.shape[1]) for nt in data.node_types}

    # Models. GAT settings are exactly the ones in the training script.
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

    print(f"{n_g} guardians, {n_p} pets | epochs {args.epochs} | seeds {seeds}")
    print(f"Parameters: " + ", ".join(f"{n} {count_params(f()):,}" for n, f in models.items()) + "\n")

    runs = []  # one dict per (model, seed)
    for seed in seeds:
        split = make_split(compat, pet_species, seed)
        print(f"--- seed {seed}: {len(split['train'])} train / {len(split['val'])} val / "
              f"{len(split['test'])} test triplets")

        torch.manual_seed(seed)
        floor = evaluate(torch.rand(n_g, n_p), split["test"], split["test_guardians"], compat_t, pet_species)
        runs.append({"model": "Random", "seed": seed, **floor,
                     "best_val": float("nan"), "best_epoch": 0, "params": 0, "seconds": 0.0})

        for name, make in models.items():
            result = train_one(make, data, split, compat_t, pet_species, args.epochs, seed)
            runs.append({"model": name, "seed": seed, **result})
            print(f"  {name:<22} test acc {result['pairwise_acc']:.3f} | same-species {result['pairwise_acc_same_species']:.3f} "
                  f"| NDCG@10 {result['ndcg10']:.3f} | best epoch {result['best_epoch']} | {result['seconds']:.0f}s")

    # ---- summary -----------------------------------------------------------
    names = ["Random"] + list(models)
    gat_by_seed = {r["seed"]: r["pairwise_acc"] for r in runs if r["model"] == "GAT"}
    summary = []
    for name in names:
        mine = [r for r in runs if r["model"] == name]
        row = {"model": name, "params": mine[0]["params"], "runs": len(mine)}
        for key in ("pairwise_acc", "pairwise_acc_same_species", "ndcg10"):
            row[key], row[key + "_std"] = mean_std([r[key] for r in mine])
        row["wins_vs_gat"] = (
            sum(r["pairwise_acc"] > gat_by_seed[r["seed"]] for r in mine)
            if gat_by_seed and name not in ("GAT", "Random") else None
        )
        summary.append(row)

    print("\n=== Test results on guardians never used for training (mean +- std over seeds) ===")
    print(f"{'model':<22}{'params':>9}  {'pairwise acc':>15}  {'same-species acc':>17}  {'NDCG@10':>15}  {'beats GAT':>10}")
    for row in summary:
        wins = "" if row["wins_vs_gat"] is None else f"{row['wins_vs_gat']}/{row['runs']}"
        print(f"{row['model']:<22}{row['params']:>9,}  "
              f"{row['pairwise_acc']:.3f} +- {row['pairwise_acc_std']:.3f}  "
              f"{row['pairwise_acc_same_species']:.3f} +- {row['pairwise_acc_same_species_std']:.3f}  "
              f"{row['ndcg10']:.3f} +- {row['ndcg10_std']:.3f}  {wins:>10}")
    print("\n'beats GAT' = in how many seeds the model had the higher test pairwise accuracy than the GAT.")
    print("A difference smaller than the +- values is not a real difference.")

    RESULTS_DIR.mkdir(exist_ok=True)
    for filename, rows in (("model_comparison_runs.csv", runs), ("model_comparison_summary.csv", summary)):
        with open(RESULTS_DIR / filename, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            for row in rows:
                writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    print(f"\nSaved -> {RESULTS_DIR / 'model_comparison_runs.csv'} and model_comparison_summary.csv")


if __name__ == "__main__":
    main()
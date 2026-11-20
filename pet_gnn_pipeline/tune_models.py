"""
Step 7 - Tune and train for ranking accuracy (RGCN first; GAT / MLP with the same recipe)

Why the earlier numbers plateaued around 0.6 strict Precision@5 / 0.83 near-tie Precision@5:
  1. Only 420 guardians are available for training, and the model has to learn a
     function of 50 answers from them. It generalises worse than it could.
  2. Training settings (width, learning rate, loss temperatures, dropout, epochs) were
     never tuned.

What this script does
  * AUGMENTATION. The label is a known rule (rule_based_compatibility in 03_build_graph.py),
    so we can create as many extra training guardians as we like: answers are re-mixed
    from the TRAINING guardians only (never from validation / test guardians), encoded with
    the real encoder (02_feature_engineering.py) and labelled with the real rule. The
    website's "No Preference" sex answer, which no survey guardian picked, is included too.
    Synthetic guardians are used for training only; every reported number is measured on real
    guardians the model has never seen.
  * TUNING. A random search over width, depth, dropout, learning rate, weight decay, loss and
    temperatures. Trials are scored on the VALIDATION guardians only.
  * LONG TRAINING with the best epoch picked on the validation guardians.
  * CLEAN TEST SET. The 91 test guardians are the same for every run, are never used for
    training, tuning or epoch selection, and are only looked at for the final table.

Metrics
  P@5 strict      exactly Step 6's Precision@5. Capped by ties in the rule (printed below).
  P@5 ties-ok     a recommended pet is a hit if it is AS GOOD AS the rule-based 5th-best pet
                  (same score). Choosing between exactly-tied pets is not a mistake, so this
                  is the fair version of Precision@5. Its ceiling is 1.0.
  P@5 tol         the same with a 0.03 tolerance on the rule-based score.
  Precision error 1 - Precision@5 (reported for strict and ties-ok).
  Top-1 strict    the model's #1 pet is the rule-based best pet (capped by ties).
  Top-1 ties-ok   the model's #1 pet is as good as the rule-based best pet.
  Recall@5        tie-aware: relevant = every pet at least as good as the rule's 5th-best pet,
                  so the relevant set can be larger than 5. Recall = hits / relevant pets.
                  Its ceiling is below 1.0 (only 5 pets can be recommended); the ceiling is
                  printed next to the score.
  F1@5            harmonic mean of Precision@5 (ties-ok) and Recall@5 above; ceiling printed too.
  Hit Rate@5      share of guardians for whom AT LEAST ONE of the 5 recommended pets is relevant
                  (same tie-aware relevant set as Recall@5). Ceiling 1.0.
  MAP@5           Mean Average Precision at 5, same tie-aware definition of "relevant". Rewards
                  putting the relevant pets near the top of the list. Its ceiling is 1.0.
  NDCG@10         graded ranking quality of the top 10.
  K-likelihood    how much probability the model itself puts on the relevant pets. The model's
                  scores are turned into a probability over all pets with a softmax (using the
                  same temperature t_pred the model was trained with); the K-likelihood is the
                  total probability on the relevant pets (same tie-aware set as Recall@5), averaged
                  over guardians. Ceiling 1.0; the 'chance' value is what a model that ignored the
                  guardian would get. Also reported as the mean log-likelihood (ceiling 0).

Training curves
  For the FIRST seed of every final setting the script records, every few epochs, the training
  loss, the validation loss (same loss, real validation guardians), the validation Precision@5
  (ties-ok) and the validation NDCG@10. They are saved to results/curves_<model>_<setting>.csv
  and plotted to results/curves_<model>_<setting>.png (needs matplotlib; skipped if missing).

Ceilings
  The script computes the exact ceiling of every metric by scoring the test guardians with the
  rule itself (a perfect model) and prints it in a "Ceiling" table and results/ceilings<tag>.json.

Max-effort tuning (defaults): 40-trial random search over a wider space that always includes the
earlier best setting, then the top --refine trials are re-scored on two more train/validation
splits (validation guardians only) before the winner is picked, so the choice is not a lucky
split. Final training is longer (5000 epochs) with more synthetic guardians (8000).

Run from the pipeline folder (next to model.py, model_rgcn.py, compare_models.py,
evaluate_models.py and data/):
    python tune_models.py --quick                  # a few minutes: checks everything runs
    python tune_models.py                          # RGCN: 20 trials, then 5 final runs per setting
    python tune_models.py --models rgcn,gat,mlp    # the SAME recipe for every model (use this for the thesis)
    python tune_models.py --final-epochs 5000      # longer final training

Outputs: results/tuning_log_<model>.csv, results/best_config_<model>.json,
results/final_<models>.csv (e.g. final_rgcn.csv, final_gat_mlp.csv), results/curves_*.csv / .png
and a checkpoint data/best_model_<model>_tuned.pt (best config, first seed).
Use --tag NAME to add _NAME to every output file, so a second run never overwrites the first
(for example:  python tune_models.py --synthetic 0 --tag noaug).
"""
import argparse
import csv
import importlib.util
import json
import pathlib
import random
import re
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from model import PetGuardianGAT
from model_rgcn import PetGuardianRGCN
from compare_models import PetGuardianMLP, count_params, ndcg_at_k
from evaluate_models import guardian_groups, tie_diagnostic, topk_metrics

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
RESULTS_DIR = SCRIPT_DIR / "results"

AUX_DIM = 4          # guardian / pet aux features at the end of each node vector
FIXED_TEST_SEED = 42  # the test guardians are always the seed-42 test group
N_VAL = 90
MSE_WEIGHT = 50.0    # weight of the value-fitting term in the "hybrid" loss

DEFAULT_CONFIG = {
    "hidden": 64, "out_dim": 32, "layers": 2, "dropout": 0.1, "lr": 0.01,
    "weight_decay": 1e-5, "loss": "listwise", "t_pred": 0.05, "t_true": 0.02,
}
# Best setting found by the earlier 20-trial search (validation P@5 ties-ok 0.949). It is always
# included as a trial, so the wider search below can only match or beat it.
PREVIOUS_BEST = {
    "hidden": 64, "out_dim": 32, "layers": 2, "dropout": 0.0, "lr": 0.003,
    "weight_decay": 1e-4, "loss": "listwise", "t_pred": 0.1, "t_true": 0.05,
}
# Wider search around the region that worked (small model, listwise loss, low lr, weight decay,
# softer temperatures). The plain "mse" loss is left out: every mse trial in the first search
# scored 0.40-0.62 on validation, far below listwise / hybrid.
SEARCH_SPACE = {
    "hidden": [64, 128, 256],
    "out_dim": [32, 64],
    "layers": [2, 3],
    "dropout": [0.0, 0.05, 0.1],
    "lr": [0.001, 0.003, 0.01],
    "weight_decay": [0.0, 1e-5, 1e-4, 3e-4, 1e-3],
    "loss": ["listwise", "hybrid"],
    "t_pred": [0.05, 0.1, 0.2, 0.3],
    "t_true": [0.02, 0.05, 0.1],
}

# Metrics averaged over seeds in the final table / CSV
METRIC_KEYS = ("p_strict", "p_ties", "p_tol", "top1_strict", "top1_ties", "ndcg10",
               "recall_ties", "f1_ties", "recall_ceiling", "f1_ceiling",
               "map_ties", "perr_strict", "perr_ties", "klik_prob", "klik_ll", "klik_chance",
               "klik05_prob", "klik05_ll", "hit_ties")


# ---------------------------------------------------------------------------
# Loading the pipeline's own encoder and label rule
# ---------------------------------------------------------------------------
def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, SCRIPT_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Synthetic guardians (training only)
# ---------------------------------------------------------------------------
LIKERT_COLS = ["pref_activity_level", "travel_rate", "home_grooming", "petshop_visit", "meal_preparation"]
YESNO_COLS = ["air_conditioned", "prior_experience", "household_support", "has_children", "has_other_pets_household"]
BLOCK_COLS = ["pref_pet_type", "pref_breed"]  # kept together: a breed only makes sense for its species
OTHER_COLS = (["pref_age", "pref_size", "pref_temperament", "exercise", "housing", "pet_place", "pref_sex"]
              + LIKERT_COLS + YESNO_COLS)


def make_synthetic_guardians(rows, n, seed, sex_no_pref=0.2, jitter=0.15):
    """New guardians built by re-mixing the answers of the given (training) guardians:
    species+breed are copied together from one guardian, every other answer from a random
    guardian, 1-5 answers are nudged by +-1 with probability `jitter`, and some people answer
    "No Preference" for the pet's sex (the website allows it; no survey guardian chose it)."""
    rng = np.random.RandomState(seed)
    m = len(rows)
    pick = rng.randint(0, m, size=n)
    out = {col: rows[col].to_numpy()[pick] for col in BLOCK_COLS}
    for col in OTHER_COLS:
        out[col] = rows[col].to_numpy()[rng.randint(0, m, size=n)]
    df = pd.DataFrame(out)
    for col in LIKERT_COLS:
        values = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        values = np.where(np.isnan(values), 3.0, values)
        step = rng.choice([-1, 0, 1], size=n, p=[jitter / 2, 1 - jitter, jitter / 2])
        df[col] = np.clip(values + step, 1, 5)
    df.loc[rng.rand(n) < sex_no_pref, "pref_sex"] = "No Preference"
    return df


def encode_guardians(df, fe):
    """Answers -> (shared vector, aux vector), exactly what the model receives for a guardian."""
    records = df.to_dict("records")
    shared = np.stack([fe.guardian_feature_vector(r) for r in records]).astype(np.float32)
    aux = np.stack([fe.guardian_aux_vector(r) for r in records]).astype(np.float32)
    return shared, aux


def split_guardians(n_g, seed):
    """Test guardians are identical for every run; train / validation are re-split per seed."""
    test = guardian_groups(n_g, FIXED_TEST_SEED)[2]
    rest = np.random.RandomState(seed).permutation(np.setdiff1d(np.arange(n_g), test))
    return rest[:-N_VAL], rest[-N_VAL:], test


# ---------------------------------------------------------------------------
# Models, losses, metrics
# ---------------------------------------------------------------------------
def build_model(kind, in_dims, cfg):
    if kind == "rgcn":
        return PetGuardianRGCN(in_dims, hidden_dim=cfg["hidden"], out_dim=cfg["out_dim"],
                               num_layers=cfg["layers"], dropout=cfg["dropout"])
    if kind == "gat":
        return PetGuardianGAT(in_dims, hidden_dim=cfg["hidden"], out_dim=cfg["out_dim"], heads=4,
                              num_layers=cfg["layers"], dropout=cfg["dropout"])
    if kind == "mlp":
        return PetGuardianMLP(in_dims, hidden_dim=cfg["hidden"], out_dim=cfg["out_dim"], dropout=cfg["dropout"])
    raise ValueError(f"unknown model '{kind}'")


def ranking_loss(kind, scores, target, rows, t_pred, t_true):
    """Looks at every pet for each guardian. listwise = push the model's ranking toward the rule's
    ranking; mse = fit the score values; hybrid = both."""
    s, c = scores[rows], target[rows]
    listwise = -(F.softmax(c / t_true, dim=1) * F.log_softmax(s / t_pred, dim=1)).sum(dim=1).mean()
    if kind == "listwise":
        return listwise
    mse = F.mse_loss(s, c)
    return 100.0 * mse if kind == "mse" else listwise + MSE_WEIGHT * mse


def precision_ties_fast(scores, compat_t, guardians, k=5):
    """Precision@k where a pet as good as the k-th best rule-based pet counts as a hit."""
    s, c = scores[guardians], compat_t[guardians]
    pred = torch.topk(s, k, dim=1).indices
    kth = torch.topk(c, k, dim=1).values[:, -1:]
    return (torch.gather(c, 1, pred) >= kth - 1e-6).float().mean().item()


def recall_f1_ties(s, compat, guardians, k=5, tol=1e-6):
    """Tie-aware Recall@k / F1@k. Relevant = every pet at least as good as the rule's k-th best
    (minus tol), so the relevant set can be larger than k. Also returns the best possible
    (ceiling) recall and F1, because you can only recommend k pets."""
    s = np.asarray(s)[guardians]
    c = np.asarray(compat)[guardians]
    pred = np.argsort(-s, axis=1)[:, :k]
    kth = np.sort(c, axis=1)[:, ::-1][:, k - 1:k]
    rel = c >= kth - tol
    hits = np.take_along_axis(rel, pred, axis=1).sum(axis=1)
    n_rel = rel.sum(axis=1)
    precision = hits / k
    recall = hits / n_rel
    f1 = np.where(hits > 0, 2 * precision * recall / np.maximum(precision + recall, 1e-12), 0.0)
    rec_ceiling = k / n_rel                      # best case: all k recommendations are relevant
    f1_ceiling = 2 * rec_ceiling / (1 + rec_ceiling)
    return {"recall": float(recall.mean()), "f1": float(f1.mean()),
            "recall_ceiling": float(rec_ceiling.mean()), "f1_ceiling": float(f1_ceiling.mean())}


def map_at_k_ties(s, compat, guardians, k=5, tol=1e-6):
    """Mean Average Precision at k with the same tie-aware 'relevant' set as recall_f1_ties.
    AP@k = (1/k) * sum over ranks i<=k of Precision@i * [pet at rank i is relevant].
    The relevant set always has at least k pets, so the denominator is k and the ceiling is 1.0."""
    s = np.asarray(s)[guardians]
    c = np.asarray(compat)[guardians]
    pred = np.argsort(-s, axis=1)[:, :k]
    kth = np.sort(c, axis=1)[:, ::-1][:, k - 1:k]
    rel = c >= kth - tol
    hit = np.take_along_axis(rel, pred, axis=1).astype(float)
    prec_at_i = np.cumsum(hit, axis=1) / np.arange(1, k + 1)
    return float(((prec_at_i * hit).sum(axis=1) / k).mean())


def hit_rate_ties(s, compat, guardians, k=5, tol=1e-6):
    """Hit Rate@k: share of guardians with at least one relevant pet among the k recommended
    (relevant = as good as the rule's k-th best pet, so ties count)."""
    s = np.asarray(s)[guardians]
    c = np.asarray(compat)[guardians]
    pred = np.argsort(-s, axis=1)[:, :k]
    kth = np.sort(c, axis=1)[:, ::-1][:, k - 1:k]
    rel = c >= kth - tol
    return float(np.take_along_axis(rel, pred, axis=1).any(axis=1).mean())


def topk_likelihood(s, compat, guardians, k=5, temp=0.05, tol=1e-6):
    """K-likelihood: softmax(score / temp) over all pets, then the total probability that falls on
    the relevant pets (every pet at least as good as the rule's k-th best). Returns
    (mean probability, mean log-probability, chance level = share of pets that are relevant)."""
    z = np.asarray(s, dtype=float)[guardians] / temp
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    c = np.asarray(compat)[guardians]
    kth = np.sort(c, axis=1)[:, ::-1][:, k - 1:k]
    rel = c >= kth - tol
    mass = (p * rel).sum(axis=1)
    return float(mass.mean()), float(np.log(np.maximum(mass, 1e-12)).mean()), float(rel.mean(axis=1).mean())


def test_metrics(scores_real, compat, compat_t, test_g, k, tol, t_pred=0.05):
    s = scores_real.numpy()
    wide = topk_metrics(s, compat, test_g, k, tol)
    ties = topk_metrics(s, compat, test_g, k, 1e-6)
    rf = recall_f1_ties(s, compat, test_g, k, 1e-6)
    kl_prob, kl_ll, kl_chance = topk_likelihood(s, compat, test_g, k, t_pred, 1e-6)
    kl05_prob, kl05_ll, _ = topk_likelihood(s, compat, test_g, k, 0.05, 1e-6)   # same temperature for every model
    return {
        "p_strict": wide["precision"], "p_ties": ties["precision_tol"], "p_tol": wide["precision_tol"],
        "top1_ties": ties["top1_tol"], "top1_strict": wide["top1"],
        "ndcg10": ndcg_at_k(scores_real, compat_t, torch.as_tensor(test_g)),
        "recall_ties": rf["recall"], "f1_ties": rf["f1"],
        "recall_ceiling": rf["recall_ceiling"], "f1_ceiling": rf["f1_ceiling"],
        "map_ties": map_at_k_ties(s, compat, test_g, k, 1e-6),
        "perr_strict": 1.0 - wide["precision"], "perr_ties": 1.0 - ties["precision_tol"],
        "klik_prob": kl_prob, "klik_ll": kl_ll, "klik_chance": kl_chance,
        "klik05_prob": kl05_prob, "klik05_ll": kl05_ll,
        "hit_ties": hit_rate_ties(s, compat, test_g, k, 1e-6),
    }


# ---------------------------------------------------------------------------
# Saving / plotting the training curves
# ---------------------------------------------------------------------------
def save_curves(history, label, kind, tag, best_epoch, k):
    """Writes results/curves_<kind>_<setting><tag>.csv and, if matplotlib is installed, a .png."""
    safe = re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_").lower()
    stem = RESULTS_DIR / f"curves_{kind}_{safe}{tag}"
    cols = ["epoch", "train_loss", "val_loss", "val_p_ties", "val_ndcg10"]
    with open(f"{stem}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(history)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"  (matplotlib not installed, saved {stem.name}.csv only; run: pip install matplotlib)")
        return
    ep = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    ax1.plot(ep, [h["train_loss"] for h in history], label="Training loss")
    ax1.plot(ep, [h["val_loss"] for h in history], label="Validation loss")
    ax1.axvline(best_epoch, color="gray", linestyle=":", label=f"Best epoch ({best_epoch})")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training and validation loss")
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax2.plot(ep, [h["val_p_ties"] for h in history], label=f"Validation P@{k} (ties-ok)")
    ax2.plot(ep, [h["val_ndcg10"] for h in history], label="Validation NDCG@10")
    ax2.axvline(best_epoch, color="gray", linestyle=":", label=f"Best epoch ({best_epoch})")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.set_ylim(0, 1.02)
    ax2.set_title("Validation metrics")
    ax2.legend(loc="lower right")
    ax2.grid(alpha=0.3)
    fig.suptitle(f"{kind.upper()} - {label}")
    fig.tight_layout()
    fig.savefig(f"{stem}.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# One training run
# ---------------------------------------------------------------------------
def run_one(kind, cfg, epochs, seed, ctx, use_syn, with_test=False, eval_every=10, k=5, tol=0.03):
    data, compat, compat_t, n_g = ctx["data"], ctx["compat"], ctx["compat_t"], ctx["n_g"]
    train_g, val_g, test_g = split_guardians(n_g, seed)

    x_dict = dict(data.x_dict)
    edge_index_dict = dict(data.edge_index_dict)
    edge_attr_dict = {("pet", "similar_to", "pet"): data["pet", "similar_to", "pet"].edge_attr}
    target = compat_t
    train_rows = torch.as_tensor(train_g, dtype=torch.long)
    if use_syn:
        syn_x, syn_compat = ctx["get_syn"](seed)
        n_syn = syn_x.shape[0]
        x_dict["guardian"] = torch.cat([x_dict["guardian"], torch.as_tensor(syn_x)], dim=0)
        new_ids = torch.arange(n_g, n_g + n_syn)
        key = ("guardian", "self", "guardian")
        edge_index_dict[key] = torch.cat([edge_index_dict[key], torch.stack([new_ids, new_ids])], dim=1)
        target = torch.cat([compat_t, torch.as_tensor(syn_compat, dtype=torch.float32)], dim=0)
        train_rows = torch.cat([train_rows, new_ids])
    val_rows = torch.as_tensor(val_g, dtype=torch.long)

    torch.manual_seed(seed)
    model = build_model(kind, ctx["in_dims"], cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=cfg["lr"] * 0.02)

    start = time.time()
    best = {"val": -1.0, "val_ndcg": 0.0, "epoch": 0, "state": None}
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        h = model(x_dict, edge_index_dict, edge_attr_dict)
        scores = model.compatibility_scores(h["guardian"], h["pet"])
        loss = ranking_loss(cfg["loss"], scores, target, train_rows, cfg["t_pred"], cfg["t_true"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        if epoch % eval_every == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                h = model(x_dict, edge_index_dict, edge_attr_dict)
                scores = model.compatibility_scores(h["guardian"], h["pet"])
                val = precision_ties_fast(scores, compat_t, val_rows, k)
                val_ndcg = ndcg_at_k(scores[:n_g], compat_t, val_rows)
                val_loss = ranking_loss(cfg["loss"], scores, target, val_rows, cfg["t_pred"], cfg["t_true"]).item()
            history.append({"epoch": epoch, "train_loss": float(loss.item()), "val_loss": val_loss,
                            "val_p_ties": val, "val_ndcg10": float(val_ndcg)})
            if (val, val_ndcg) > (best["val"], best["val_ndcg"]):
                best = {"val": val, "val_ndcg": val_ndcg, "epoch": epoch,
                        "state": {n: v.detach().clone() for n, v in model.state_dict().items()}}

    result = {"val_p_ties": best["val"], "val_ndcg10": best["val_ndcg"], "best_epoch": best["epoch"],
              "params": count_params(model), "seconds": time.time() - start, "state": best["state"],
              "history": history}
    if with_test:
        model.load_state_dict(best["state"])
        model.eval()
        with torch.no_grad():
            h = model(x_dict, edge_index_dict, edge_attr_dict)
            scores = model.compatibility_scores(h["guardian"], h["pet"])[:n_g]
        result.update(test_metrics(scores, compat, compat_t, test_g, k, tol, cfg["t_pred"]))
    return result


def mean_std(values):
    values = np.array(values, dtype=float)
    return float(values.mean()), (float(values.std(ddof=1)) if len(values) > 1 else 0.0)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="rgcn", help="comma-separated: rgcn,gat,mlp")
    parser.add_argument("--trials", type=int, default=40, help="random-search trials per model")
    parser.add_argument("--trial-epochs", type=int, default=1500)
    parser.add_argument("--refine", type=int, default=3, help="re-score the top N trials on 2 more validation splits (0 = off)")
    parser.add_argument("--final-epochs", type=int, default=5000)
    parser.add_argument("--seeds", type=int, default=5, help="final runs per setting")
    parser.add_argument("--synthetic", type=int, default=8000, help="synthetic training guardians (0 = none)")
    parser.add_argument("--sex-no-pref", type=float, default=0.2)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--tol", type=float, default=0.03)
    parser.add_argument("--tag", default="", help="added to every output file name, so runs do not overwrite each other")
    parser.add_argument("--quick", action="store_true", help="tiny run just to check everything works")
    args = parser.parse_args()
    if args.quick:
        args.trials, args.trial_epochs, args.final_epochs, args.seeds, args.synthetic = 3, 100, 150, 2, 500
        args.refine = 1
    kinds = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    tag = f"_{args.tag}" if args.tag else ""
    final_path = RESULTS_DIR / f"final_{'_'.join(kinds)}{tag}.csv"
    seeds = [42 + i for i in range(args.seeds)]
    k, tol = args.k, args.tol

    obj = torch.load(DATA_DIR / "graph.pt", weights_only=False)
    data, compat = obj["data"], obj["compat"]
    n_g, n_p = compat.shape
    compat_t = torch.as_tensor(compat, dtype=torch.float32)
    guardians_df = pd.read_csv(DATA_DIR / "guardians_clean.csv")
    assert len(guardians_df) == n_g, "guardians_clean.csv and graph.pt have a different number of guardians"
    in_dims = {nt: int(data[nt].x.shape[1]) for nt in data.node_types}

    fe = load_module("feature_engineering", "02_feature_engineering.py")
    bg = load_module("build_graph", "03_build_graph.py")
    pet_shared = data["pet"].x.numpy()[:, :-AUX_DIM]
    check = bg.rule_based_compatibility(data["guardian"].x.numpy()[:, :-AUX_DIM], pet_shared, None, None)
    assert np.allclose(check, compat, atol=1e-4), (
        "The compatibility rule recomputed here does not match graph.pt. Re-run 02 and 03, or tell me about it.")

    syn_cache = {}

    def get_syn(seed):
        if seed not in syn_cache:
            train_g = split_guardians(n_g, seed)[0]
            df = make_synthetic_guardians(guardians_df.iloc[train_g], args.synthetic, seed * 7 + 1, args.sex_no_pref)
            shared, aux = encode_guardians(df, fe)
            syn_cache[seed] = (np.concatenate([shared, aux], axis=1),
                               bg.rule_based_compatibility(shared, pet_shared, None, None))
        return syn_cache[seed]

    ctx = {"data": data, "compat": compat, "compat_t": compat_t, "n_g": n_g, "in_dims": in_dims, "get_syn": get_syn}

    ceiling = tie_diagnostic(compat, k, tol)[3]
    print(f"{n_g} guardians x {n_p} pets | models {kinds} | synthetic guardians {args.synthetic} | seeds {seeds}")
    print(f"Strict Precision@{k} cannot realistically exceed about {ceiling:.3f} (ties in the rule-based ranking); "
          f"'ties-ok' removes that cap.")
    print(f"Test guardians (fixed, never used for training or tuning): {len(split_guardians(n_g, 42)[2])}\n")

    RESULTS_DIR.mkdir(exist_ok=True)
    final_rows = []
    # Exact ceilings: score the test guardians with the rule itself (a perfect model).
    oracle = test_metrics(compat_t[:n_g], compat, compat_t, split_guardians(n_g, 42)[2], k, tol, 0.05)

    for kind in kinds:
        print("=" * 78)
        print(f"{kind.upper()}: random search ({args.trials} trials x {args.trial_epochs} epochs), scored on VALIDATION guardians")
        print("=" * 78)
        rng = random.Random(0)
        configs = [dict(DEFAULT_CONFIG), dict(PREVIOUS_BEST)] + [
            {name: rng.choice(options) for name, options in SEARCH_SPACE.items()} for _ in range(max(0, args.trials - 2))]
        log = []
        for i, cfg in enumerate(configs):
            res = run_one(kind, cfg, args.trial_epochs, 42, ctx, use_syn=args.synthetic > 0)
            log.append({"trial": i, **cfg, "val_p_ties": res["val_p_ties"], "val_ndcg10": res["val_ndcg10"],
                        "best_epoch": res["best_epoch"], "params": res["params"], "seconds": round(res["seconds"], 1)})
            mark = "  (default)" if i == 0 else ("  (previous best)" if i == 1 else "")   # NOTE: was `tag`, which overwrote the file-name tag
            print(f"  trial {i:>2}: val P@{k} ties-ok {res['val_p_ties']:.3f} | val NDCG@10 {res['val_ndcg10']:.3f} | "
                  f"{cfg['hidden']}x{cfg['layers']} drop {cfg['dropout']} lr {cfg['lr']} wd {cfg['weight_decay']} "
                  f"{cfg['loss']} tp {cfg['t_pred']} tt {cfg['t_true']} | {res['seconds']:.0f}s{mark}")
        for row in log:
            row["refined_val_p_ties"], row["refined_val_ndcg10"] = "", ""
        candidates = sorted(log, key=lambda r: (r["val_p_ties"], r["val_ndcg10"]), reverse=True)[:max(1, args.refine)]
        if args.refine > 0:
            print(f"\nRefining the top {len(candidates)} trials on two more validation splits (seeds 43, 44)")
            for row in candidates:
                cfg = {name: row[name] for name in DEFAULT_CONFIG}
                vals, ndcgs = [row["val_p_ties"]], [row["val_ndcg10"]]
                for sd in (43, 44):
                    r = run_one(kind, cfg, args.trial_epochs, sd, ctx, use_syn=args.synthetic > 0)
                    vals.append(r["val_p_ties"])
                    ndcgs.append(r["val_ndcg10"])
                row["refined_val_p_ties"], row["refined_val_ndcg10"] = float(np.mean(vals)), float(np.mean(ndcgs))
                print(f"  trial {row['trial']:>2}: mean val P@{k} ties-ok over 3 splits {row['refined_val_p_ties']:.3f} | "
                      f"mean val NDCG@10 {row['refined_val_ndcg10']:.3f}")
            best_row = max(candidates, key=lambda r: (r["refined_val_p_ties"], r["refined_val_ndcg10"]))
        else:
            best_row = candidates[0]
        with open(RESULTS_DIR / f"tuning_log_{kind}{tag}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(log[0].keys()))
            writer.writeheader()
            writer.writerows(log)
        best_cfg = {name: best_row[name] for name in DEFAULT_CONFIG}
        with open(RESULTS_DIR / f"best_config_{kind}{tag}.json", "w") as f:
            json.dump(best_cfg, f, indent=2)
        print(f"\nBest on validation (trial {best_row['trial']}): {best_cfg}")

        # ---- final runs on the untouched test guardians --------------------------
        settings = [("default, no augmentation, 800 epochs", DEFAULT_CONFIG, 800, False)]
        if args.synthetic > 0:
            settings.append((f"default + augmentation, {args.final_epochs} ep", DEFAULT_CONFIG, args.final_epochs, True))
        settings.append((f"tuned + augmentation, {args.final_epochs} ep", best_cfg, args.final_epochs, args.synthetic > 0))
        print(f"\n{kind.upper()}: final runs ({len(seeds)} seeds per setting), measured on the test guardians")
        for label, cfg, epochs, use_syn in settings:
            runs = []
            for seed in seeds:
                res = run_one(kind, cfg, epochs, seed, ctx, use_syn, with_test=True, eval_every=10 if epochs > 800 else 5, k=k, tol=tol)
                runs.append(res)
                print(f"  {label:<40} seed {seed}: P@{k} strict {res['p_strict']:.3f} | ties-ok {res['p_ties']:.3f} | "
                      f"tol {res['p_tol']:.3f} | Top-1 {res['top1_strict']:.3f}/{res['top1_ties']:.3f} | "
                      f"R@{k} {res['recall_ties']:.3f} | F1@{k} {res['f1_ties']:.3f} | MAP@{k} {res['map_ties']:.3f} | "
                      f"K-lik {res['klik_prob']:.3f} | Hit@{k} {res['hit_ties']:.3f} | NDCG@10 {res['ndcg10']:.3f} | best epoch {res['best_epoch']} | {res['seconds']:.0f}s")
                if seed == seeds[0]:
                    save_curves(res["history"], label, kind, tag, res["best_epoch"], k)
                if label.startswith("tuned") and seed == seeds[0]:
                    torch.save({"model_state": runs[0]["state"], "in_dims": in_dims, "kind": kind, "config": cfg,
                                "epoch": runs[0]["best_epoch"]}, DATA_DIR / f"best_model_{kind}_tuned{tag}.pt")
            row = {"model": kind.upper(), "setting": label, "params": runs[0]["params"], "runs": len(runs)}
            for key in METRIC_KEYS:
                row[key], row[key + "_std"] = mean_std([r[key] for r in runs])
            final_rows.append(row)
        print()

    # ---- table 1: precision + NDCG --------------------------------------------------
    header = (f"{'model / setting':<46}{'params':>9}  {f'P@{k} strict':>14}  {f'P@{k} ties-ok':>14}  "
              f"{f'P@{k} tol {tol}':>15}  {'Top-1 ties-ok':>14}  {'NDCG@10':>13}")
    print("=" * len(header))
    print(f"Test guardians, K={k}, mean +- std over {len(seeds)} seeds (benchmark: rule-based compatibility ranking)")
    print("=" * len(header))
    print(header)
    for row in final_rows:
        name = f"{row['model']} {row['setting']}"
        print(f"{name:<46}{row['params']:>9,}  " + "  ".join(
            f"{row[key]:>7.3f} +-{row[key + '_std']:.3f}" for key in ("p_strict", "p_ties", "p_tol", "top1_ties", "ndcg10")))
    print(f"\nStrict P@{k} is capped at about {ceiling:.3f} by exact ties in the rule-based ranking.")
    print("A difference smaller than the +- values is not a real difference.")

    # ---- table 2: Top-1, Recall@K, F1@K ----------------------------------------------
    print("\n" + "=" * 100)
    print(f"Top-1, Recall@{k} and F1@{k} on the test guardians (mean +- std over {len(seeds)} seeds)")
    print("=" * 100)
    print(f"{'model / setting':<46}{'Top-1 strict':>14}{'Top-1 ties-ok':>15}{f'Recall@{k}':>13}{f'F1@{k}':>11}")
    for row in final_rows:
        name = f"{row['model']} {row['setting']}"
        print(f"{name:<46}"
              f"{row['top1_strict']:>8.3f}+-{row['top1_strict_std']:.3f}"
              f"{row['top1_ties']:>9.3f}+-{row['top1_ties_std']:.3f}"
              f"{row['recall_ties']:>7.3f}+-{row['recall_ties_std']:.3f}"
              f"{row['f1_ties']:>6.3f}+-{row['f1_ties_std']:.3f}")
    last = final_rows[-1]
    print(f"\nCeilings (best possible given ties): Recall@{k} {last['recall_ceiling']:.3f} | F1@{k} {last['f1_ceiling']:.3f}")
    print("Relevant pets = every pet whose rule-based score is at least the rule's "
          f"{k}th-best score (ties count as relevant).")

    # ---- table 3: MAP and precision error ---------------------------------------------
    print("\n" + "=" * 100)
    print(f"MAP@{k} and precision error on the test guardians (mean +- std over {len(seeds)} seeds)")
    print("=" * 100)
    print(f"{'model / setting':<46}{f'MAP@{k}':>13}{f'P-error strict':>18}{f'P-error ties-ok':>19}")
    for row in final_rows:
        name = f"{row['model']} {row['setting']}"
        print(f"{name:<46}"
              f"{row['map_ties']:>7.3f}+-{row['map_ties_std']:.3f}"
              f"{row['perr_strict']:>11.3f}+-{row['perr_strict_std']:.3f}"
              f"{row['perr_ties']:>12.3f}+-{row['perr_ties_std']:.3f}")
    print(f"\nPrecision error = 1 - Precision@{k}. MAP@{k} uses the same tie-aware relevant set; its ceiling is 1.0.")
    # ---- table 4: K-likelihood ---------------------------------------------------------
    print("\n" + "=" * 100)
    print(f"K-likelihood (K={k}) on the test guardians (mean +- std over {len(seeds)} seeds)")
    print("=" * 100)
    print(f"{'model / setting':<46}{'K-likelihood':>15}{'Log-likelihood':>18}{'Chance level':>15}")
    for row in final_rows:
        name = f"{row['model']} {row['setting']}"
        print(f"{name:<46}"
              f"{row['klik_prob']:>9.3f}+-{row['klik_prob_std']:.3f}"
              f"{row['klik_ll']:>11.3f}+-{row['klik_ll_std']:.3f}"
              f"{row['klik_chance']:>10.3f}")
    print("\nK-likelihood = share of the model's softmax probability (temperature = the config's t_pred) that lands on the")
    print(f"relevant pets (rule score >= the rule's {k}th-best). Ceiling 1.0. Log-likelihood ceiling is 0.")
    print("Chance level = share of pets that are relevant, i.e. what a model that ignored the guardian would get.")
    # ---- table 4b: K-likelihood at one fixed temperature (comparable across settings) ----
    print("\n" + "=" * 100)
    print(f"K-likelihood at a FIXED temperature 0.05 for every setting (comparable across settings), K={k}")
    print("=" * 100)
    print(f"{'model / setting':<46}{'K-likelihood':>15}{'Log-likelihood':>18}{'Chance level':>15}")
    for row in final_rows:
        name = f"{row['model']} {row['setting']}"
        print(f"{name:<46}"
              f"{row['klik05_prob']:>9.3f}+-{row['klik05_prob_std']:.3f}"
              f"{row['klik05_ll']:>11.3f}+-{row['klik05_ll_std']:.3f}"
              f"{row['klik_chance']:>10.3f}")

    # ---- table 4c: hit rate ---------------------------------------------------------------
    print("\n" + "=" * 100)
    print(f"Hit Rate@{k} on the test guardians (mean +- std over {len(seeds)} seeds)")
    print("=" * 100)
    print(f"{'model / setting':<46}{f'Hit Rate@{k}':>16}")
    for row in final_rows:
        name = f"{row['model']} {row['setting']}"
        print(f"{name:<46}{row['hit_ties']:>10.3f}+-{row['hit_ties_std']:.3f}")
    print(f"\nHit Rate@{k} = share of guardians with at least one relevant pet in the {k} recommended "
          f"(relevant = rule score >= the rule's {k}th-best). Ceiling 1.0.")

    # ---- table 5: ceilings -------------------------------------------------------------
    print("\n" + "=" * 100)
    print(f"Ceiling of every metric on the test guardians (a perfect model that ranks by the rule itself)")
    print("=" * 100)
    # Strict metrics are capped by ties in the rule, so their ceiling is the tie diagnostic's value,
    # not the 1.0 you get from scoring the benchmark with itself.
    oracle["p_strict"], oracle["perr_strict"] = ceiling, 1.0 - ceiling
    ceil_items = [(f"P@{k} strict (tie cap)", "p_strict"), (f"P@{k} ties-ok", "p_ties"), (f"P@{k} tol {tol}", "p_tol"),
                  ("Top-1 ties-ok", "top1_ties"), (f"Hit Rate@{k}", "hit_ties"), (f"Recall@{k}", "recall_ceiling"),
                  (f"F1@{k}", "f1_ceiling"), (f"MAP@{k}", "map_ties"), ("NDCG@10", "ndcg10")]
    for label, key in ceil_items:
        print(f"  {label:<22}{oracle[key]:.3f}")
    print(f"  {'K-likelihood':<22}1.000 (log-likelihood 0)")
    print(f"  {'Precision error':<22}strict {oracle['perr_strict']:.3f} | ties-ok {oracle['perr_ties']:.3f} (the lowest possible)")
    print("  (No ceiling is given for strict Top-1: it depends on how ties for the single best pet are broken.)")
    with open(RESULTS_DIR / f"ceilings{tag}.json", "w") as f:
        json.dump({key: float(v) for key, v in oracle.items() if key != "top1_strict"}, f, indent=2)
    print(f"Training / validation curves saved to {RESULTS_DIR} as curves_<model>_<setting>{tag}.csv / .png (first seed).")

    with open(final_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(final_rows[0].keys()))
        writer.writeheader()
        for row in final_rows:
            writer.writerow({key: (round(v, 4) if isinstance(v, float) else v) for key, v in row.items()})
    print(f"\nSaved -> {final_path}, tuning_log_<model>{tag}.csv and best_config_<model>{tag}.json")


if __name__ == "__main__":
    main()
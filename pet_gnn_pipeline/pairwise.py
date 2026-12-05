"""
Fine-tune the saved tuned model to raise PAIRWISE ranking accuracy.

Starts from data/best_model_<model>_tuned<tag>.pt and keeps training with
    loss = listwise (as before, keeps the top-5 good)  +  PW_WEIGHT * pairwise logistic loss
The pairwise loss samples random pet pairs per guardian and pushes the model to order each pair the
way the rule does (RankNet style), so the middle / bottom of the ranking is trained too.

Best epoch = highest VALIDATION pairwise accuracy among epochs whose validation P@5 (ties-ok) is
not more than --p5-drop below the starting value. The test guardians are never used for selection.

Run next to tune_models.py:
    python finetune_pairwise.py                 # RGCN, 1500 epochs, a few minutes
    python finetune_pairwise.py --epochs 3000 --pw-weight 5
    python finetune_pairwise.py --models rgcn --tag noaug
Outputs: data/best_model_<model>_pairwise<tag>.pt, results/finetune_pairwise_<model><tag>.csv (curve)
"""
import argparse
import csv

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import tune_models as tm


def pairwise_acc_torch(scores, compat_t, rows, tol=1e-6):
    """Share of pet pairs (rule says i strictly better than j) that the model orders the same way."""
    accs = []
    for r in rows.tolist():
        s, c = scores[r], compat_t[r]
        better = (c[:, None] - c[None, :]) > tol
        n = better.sum().item()
        if n:
            accs.append((((s[:, None] > s[None, :]) & better).sum().item()) / n)
    return float(np.mean(accs))


def pairwise_loss(scores, target, rows, n_pairs, temp, min_gap):
    """RankNet loss on random pet pairs: for pets i, j with rule scores c_i > c_j + min_gap, penalise
    softplus(-(s_i - s_j) / temp). Pairs with a bigger rule gap get a bigger weight."""
    s, c = scores[rows], target[rows]
    n_pets = s.shape[1]
    i = torch.randint(0, n_pets, (s.shape[0], n_pairs))
    j = torch.randint(0, n_pets, (s.shape[0], n_pairs))
    dc = torch.gather(c, 1, i) - torch.gather(c, 1, j)
    ds = torch.gather(s, 1, i) - torch.gather(s, 1, j)
    mask = dc.abs() > min_gap
    w = dc.abs() * mask
    loss = F.softplus(-torch.sign(dc) * ds / temp) * w
    return loss.sum() / w.sum().clamp_min(1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="rgcn")
    ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--pw-weight", type=float, default=3.0, help="weight of the pairwise term")
    ap.add_argument("--pw-temp", type=float, default=0.05)
    ap.add_argument("--pairs", type=int, default=512, help="random pet pairs per guardian per epoch")
    ap.add_argument("--min-gap", type=float, default=0.01, help="ignore pairs closer than this in rule score")
    ap.add_argument("--p5-drop", type=float, default=0.02, help="allowed fall of validation P@5 vs the start")
    ap.add_argument("--synthetic", type=int, default=8000)
    ap.add_argument("--sex-no-pref", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--tol", type=float, default=0.03)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    k, tol, seed = args.k, args.tol, args.seed
    tag = f"_{args.tag}" if args.tag else ""

    obj = torch.load(tm.DATA_DIR / "graph.pt", weights_only=False)
    data, compat = obj["data"], obj["compat"]
    n_g, n_p = compat.shape
    compat_t = torch.as_tensor(compat, dtype=torch.float32)
    in_dims = {nt: int(data[nt].x.shape[1]) for nt in data.node_types}
    train_g, val_g, test_g = tm.split_guardians(n_g, seed)

    x_dict = dict(data.x_dict)
    edge_index_dict = dict(data.edge_index_dict)
    edge_attr_dict = {("pet", "similar_to", "pet"): data["pet", "similar_to", "pet"].edge_attr}
    target = compat_t
    train_rows = torch.as_tensor(train_g, dtype=torch.long)
    val_rows = torch.as_tensor(val_g, dtype=torch.long)

    if args.synthetic > 0:  # same augmentation as tune_models.py (training guardians only)
        fe = tm.load_module("feature_engineering", "02_feature_engineering.py")
        bg = tm.load_module("build_graph", "03_build_graph.py")
        guardians_df = pd.read_csv(tm.DATA_DIR / "guardians_clean.csv")
        pet_shared = data["pet"].x.numpy()[:, :-tm.AUX_DIM]
        df = tm.make_synthetic_guardians(guardians_df.iloc[train_g], args.synthetic, seed * 7 + 1, args.sex_no_pref)
        shared, aux = tm.encode_guardians(df, fe)
        syn_x = np.concatenate([shared, aux], axis=1)
        syn_compat = bg.rule_based_compatibility(shared, pet_shared, None, None)
        x_dict["guardian"] = torch.cat([x_dict["guardian"], torch.as_tensor(syn_x)], dim=0)
        new_ids = torch.arange(n_g, n_g + syn_x.shape[0])
        key = ("guardian", "self", "guardian")
        edge_index_dict[key] = torch.cat([edge_index_dict[key], torch.stack([new_ids, new_ids])], dim=1)
        target = torch.cat([compat_t, torch.as_tensor(syn_compat, dtype=torch.float32)], dim=0)
        train_rows = torch.cat([train_rows, new_ids])

    def score_all(model):
        h = model(x_dict, edge_index_dict, edge_attr_dict)
        return model.compatibility_scores(h["guardian"], h["pet"])

    def test_report(model, cfg):
        model.eval()
        with torch.no_grad():
            sc = score_all(model)[:n_g]
        m = tm.test_metrics(sc, compat, compat_t, test_g, k, tol, cfg["t_pred"])
        m["pairwise"] = pairwise_acc_torch(sc, compat_t, torch.as_tensor(test_g))
        return m

    for kind in [m.strip().lower() for m in args.models.split(",") if m.strip()]:
        path = tm.DATA_DIR / f"best_model_{kind}_tuned{tag}.pt"
        ck = torch.load(path, weights_only=False)
        cfg = ck["config"]
        torch.manual_seed(seed)
        model = tm.build_model(kind, in_dims, cfg)
        model.load_state_dict(ck["model_state"])

        before = test_report(model, cfg)
        model.eval()
        with torch.no_grad():
            sc = score_all(model)
            p5_start = tm.precision_ties_fast(sc, compat_t, val_rows, k)
            pw_start = pairwise_acc_torch(sc, compat_t, val_rows)
        print(f"{kind.upper()} start: val pairwise {pw_start:.3f} | val P@{k} {p5_start:.3f} | "
              f"test pairwise {before['pairwise']:.3f} | test P@{k} {before['p_ties']:.3f}")

        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=cfg["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.02)
        best = {"pw": pw_start, "epoch": 0, "state": {n: v.detach().clone() for n, v in model.state_dict().items()}}
        history = []
        for epoch in range(1, args.epochs + 1):
            model.train()
            opt.zero_grad()
            scores = score_all(model)
            lw = tm.ranking_loss(cfg["loss"], scores, target, train_rows, cfg["t_pred"], cfg["t_true"])
            pw = pairwise_loss(scores, target, train_rows, args.pairs, args.pw_temp, args.min_gap)
            loss = lw + args.pw_weight * pw
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if epoch % 10 == 0 or epoch == args.epochs:
                model.eval()
                with torch.no_grad():
                    sc = score_all(model)
                    p5 = tm.precision_ties_fast(sc, compat_t, val_rows, k)
                    vpw = pairwise_acc_torch(sc, compat_t, val_rows)
                history.append({"epoch": epoch, "train_loss": loss.item(), "val_pairwise": vpw, "val_p5_ties": p5})
                if p5 >= p5_start - args.p5_drop and vpw > best["pw"]:
                    best = {"pw": vpw, "epoch": epoch,
                            "state": {n: v.detach().clone() for n, v in model.state_dict().items()}}
                if epoch % 100 == 0:
                    print(f"  epoch {epoch:>5}: loss {loss.item():.4f} | val pairwise {vpw:.3f} | val P@{k} {p5:.3f}")

        model.load_state_dict(best["state"])
        after = test_report(model, cfg)
        print(f"\n{kind.upper()} best epoch {best['epoch']} (val pairwise {best['pw']:.3f})")
        print(f"{'':<12}{'Pairwise':>10}{f'P@{k} strict':>13}{f'P@{k} ties':>12}{f'Recall@{k}':>11}{f'F1@{k}':>9}"
              f"{'Top1 strict':>13}{'Top1 ties':>11}")
        for name, m in (("before", before), ("after", after)):
            print(f"{name:<12}{m['pairwise']:>10.3f}{m['p_strict']:>13.3f}{m['p_ties']:>12.3f}"
                  f"{m['recall_ties']:>11.3f}{m['f1_ties']:>9.3f}{m['top1_strict']:>13.3f}{m['top1_ties']:>11.3f}")

        tm.RESULTS_DIR.mkdir(exist_ok=True)
        torch.save({"model_state": best["state"], "in_dims": in_dims, "kind": kind, "config": cfg,
                    "epoch": best["epoch"]}, tm.DATA_DIR / f"best_model_{kind}_pairwise{tag}.pt")
        with open(tm.RESULTS_DIR / f"finetune_pairwise_{kind}{tag}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            w.writeheader()
            w.writerows(history)
        print(f"Saved -> data/best_model_{kind}_pairwise{tag}.pt and results/finetune_pairwise_{kind}{tag}.csv")


if __name__ == "__main__":
    main()
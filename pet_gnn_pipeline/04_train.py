"""
Step 5 - Training

Since the platform hasn't been deployed yet, there is no real Guardian<->Pet
interaction log (views/shortlists/adoptions) to train Reinforcement Learning
on (Chapter III-E.2 needs that). What we CAN do now is pretrain the GAT so
that its cosine-similarity compatibility scores already reflect sound
lifestyle/temperament matching logic, using the rule-based compatibility
matrix from 03_build_graph.py as a weak-supervision ranking signal.

Training objective: pairwise (BPR-style) ranking loss -- for each guardian,
pets the heuristic ranks as more compatible should get a higher cosine
score than pets it ranks as less compatible.

Once the web platform is live and logs real clicks/shortlists/adoptions,
replace `rule_based_compatibility()` with real interaction-derived rewards
and continue training the same model with the Bellman update (Fig. 11) --
the GAT architecture and cosine-similarity head do not need to change.
"""
import numpy as np
import torch
import torch.nn.functional as F
from model import PetGuardianGAT

import pathlib
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = str(SCRIPT_DIR / "data")
torch.manual_seed(42)
np.random.seed(42)


def load_graph():
    obj = torch.load(f"{DATA_DIR}/graph.pt", weights_only=False)
    return obj["data"], obj["compat"], obj["guardian_ids"], obj["pet_ids"]


def sample_pairs(compat, pet_species=None, n_pairs=2000, margin_gap=0.15,
                  same_species_ratio=0.7, same_species_margin=0.06):
    """Sample (guardian, pos_pet, neg_pet) triplets where heuristic
    compat[g, pos] > compat[g, neg] + margin_gap.

    Species dominates the compatibility heuristic (a cat vs. a dog differ by
    ~1.0, while two cats differ by at most the lifestyle-attribute spread).
    Left to uniform random sampling, the vast majority of "easy" triplets end
    up being cross-species contrasts, and the model never gets much gradient
    signal for the *within*-species ranking that actually matters once
    species is already respected. `same_species_ratio` forces most triplets
    to compare two pets of the SAME species (using a smaller margin, since
    within-species compatibility gaps are naturally small), with the
    remainder left as ordinary any-species triplets so cross-species
    separation is still reinforced.

    same_species_margin=0.06: the median same-species compatibility gap in
    this heuristic is ~0.011 -- differences below ~0.03-0.05 are close to
    the resolution limit of a heuristic built on coarse categorical
    encodings (roughly noise, not real signal). 0.06 keeps the task focused
    on genuinely learnable within-species distinctions instead of asking the
    model to resolve near-ties the heuristic itself can't reliably support.
    """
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


def split_edges(edge_index_dict, edge_attr_dict, holdout=0.0):
    # kept simple: full graph used for message passing (transductive setting,
    # standard for small heterogeneous recommendation graphs like this one)
    return edge_index_dict, edge_attr_dict


def main(epochs=400, lr=0.01, weight_decay=1e-5, temperature=0.05):
    data, compat, guardian_ids, pet_ids = load_graph()

    in_dims = {ntype: data[ntype].x.shape[1] for ntype in data.node_types}
    model = PetGuardianGAT(in_dims, hidden_dim=64, out_dim=32, heads=4, num_layers=2, dropout=0.1)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)

    x_dict = data.x_dict
    edge_index_dict = data.edge_index_dict
    edge_attr_dict = {("pet", "similar_to", "pet"): data["pet", "similar_to", "pet"].edge_attr}

    n_g, n_p = compat.shape
    n_pairs = max(3000, n_g * 15)  # scale sampled triplets with dataset size
    # species one-hot lives in the first 4 dims of the pet shared feature block
    pet_species = data["pet"].x[:, :4].argmax(dim=1).numpy()
    triplets = sample_pairs(compat, pet_species=pet_species, n_pairs=n_pairs)
    triplets_t = torch.tensor(triplets, dtype=torch.long)
    n_train = int(len(triplets_t) * 0.85)
    perm = torch.randperm(len(triplets_t))
    train_idx, val_idx = perm[:n_train], perm[n_train:]

    print(f"Training triplets: {len(train_idx)}, validation triplets: {len(val_idx)}")

    best_val_acc = 0.0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        h_dict = model(x_dict, edge_index_dict, edge_attr_dict)
        h_g, h_p = h_dict["guardian"], h_dict["pet"]
        scores = model.compatibility_scores(h_g, h_p)  # (n_g, n_p)

        tr = triplets_t[train_idx]
        pos_scores = scores[tr[:, 0], tr[:, 1]]
        neg_scores = scores[tr[:, 0], tr[:, 2]]
        # Temperature-scaled BPR loss. Plain softplus(-(pos-neg)) saturates
        # for almost any positive gap, so the model has no pressure to make
        # cosine scores actually SPREAD OUT -- it'll happily collapse
        # everything to ~0.998+ as long as the order is technically right
        # (this is what was happening before: correct ranking, useless
        # absolute scores). Dividing by a small temperature amplifies the
        # loss's sensitivity to small gaps, forcing the model to carve out
        # real separation in cosine-similarity space to drive the loss down.
        loss = F.softplus(-(pos_scores - neg_scores) / temperature).mean()  # BPR loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            h_dict = model(x_dict, edge_index_dict, edge_attr_dict)
            scores = model.compatibility_scores(h_dict["guardian"], h_dict["pet"])
            vl = triplets_t[val_idx]
            val_acc = (scores[vl[:, 0], vl[:, 1]] > scores[vl[:, 0], vl[:, 2]]).float().mean().item()

        history.append({"epoch": epoch, "loss": loss.item(), "val_pairwise_acc": val_acc})
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({"model_state": model.state_dict(), "in_dims": in_dims,
                        "epoch": epoch, "val_pairwise_acc": val_acc},
                       f"{DATA_DIR}/best_model.pt")

        if epoch % 40 == 0 or epoch == 1:
            lr_now = scheduler.get_last_lr()[0]
            print(f"Epoch {epoch:4d} | loss {loss.item():.4f} | val pairwise-ranking acc {val_acc:.3f} | lr {lr_now:.5f}")

    print(f"\nBest validation pairwise-ranking accuracy: {best_val_acc:.3f}")
    print(f"Model checkpoint saved -> {DATA_DIR}/best_model.pt")
    return history


if __name__ == "__main__":
    main()
"""Build LLM-ESR's input files from our preprocessed splits (CPU only).

LLM-ESR (NeurIPS'24) is a standalone code base (not RecBole). Its generator reads
`data/<ds>/handled/inter.txt` ("user item" lines, per user in chronological order) and
does its own leave-one-out split (train = seq[:-2], valid = seq[-2], test = seq[-1]),
which is the same split as ours. The models load three more files from the same folder:

  itm_emb_np.pkl        item "LLM" embedding, (n_items, D), row r = our item id r+1
                        (LLM-ESR prepends the PAD row and appends the MASK row itself)
  pca64_itm_emb_np.pkl  PCA of the above to the hidden size (64), initialises the ID view
  sim_user_100.pkl      list over users (ascending user id) of the 100 most similar users

Feature substitution: instead of an LLM embedding of the item text we use the same frozen
text channel every other baseline reads (vlm_emb.npy[:, 0, :], 256-d). Similar users are
ranked by the cosine of the mean L2-normalised item-text vector of each user's training
history (all but the last two items), which is the role the LLM user embedding plays in
the authors' retrieval notebook.

Writes <work_dir>/data/<llm_esr_name>/handled/; run_llmesr.py runs LLM-ESR from <work_dir>.

  python -m baselines.adapters.llm_esr.prepare_data --dataset beauty
"""
import json
import os
import pickle

import numpy as np

from baselines.adapters.common import config_parser, parse_with_config, processed_name, resolve

TEXT_CHANNEL = 0
# LLM-ESR dataset names (its main.py --dataset choices, extended by our patch)
LLM_ESR_NAME = {"beauty": "beauty", "toys": "toys", "games": "games", "home": "home", "microlens": "microlens"}


def l2norm(x, axis=-1, eps=1e-8):
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + eps)


def pca_coords(itm_emb, pca_dim):
    """SVD-based PCA coordinates (no sklearn), as used for the ID-view initialisation."""
    X = itm_emb - itm_emb.mean(axis=0, keepdims=True)
    U, S, _Vt = np.linalg.svd(X, full_matrices=False)
    return (U[:, :pca_dim] * S[:pca_dim]).astype(np.float32)


def similar_users(user_emb, sim_k, chunk=2048):
    """Top-sim_k users by cosine (self excluded), sorted by decreasing similarity.
    user_emb must be L2-normalised; indices are 0-based rows of user_emb."""
    n_users = user_emb.shape[0]
    out = [None] * n_users
    for start in range(0, n_users, chunk):
        end = min(start + chunk, n_users)
        sims = user_emb[start:end] @ user_emb.T
        for r in range(end - start):
            gi = start + r
            sims[r, gi] = -1e9
            top = np.argpartition(-sims[r], sim_k)[:sim_k]
            top = top[np.argsort(-sims[r, top])]
            out[gi] = top.astype(np.int64).tolist()
    return out


def build(src, handled, sim_k=100, pca_dim=64):
    os.makedirs(handled, exist_ok=True)
    sequences = json.load(open(os.path.join(src, "sequences.json")))
    vlm = np.load(os.path.join(src, "vlm_emb.npy"))          # (n_items+1, C, 256), our-id order, row 0 = PAD
    text = vlm[:, TEXT_CHANNEL, :].astype(np.float32)
    n_items = text.shape[0] - 1

    # 1. inter.txt: our item ids verbatim, users in ascending id order (= LLM-ESR's user order)
    users_sorted = sorted(sequences.keys(), key=lambda u: int(u))
    with open(os.path.join(handled, "inter.txt"), "w") as f:
        for u in users_sorted:
            for it in sequences[u]:
                f.write(f"{int(u)} {int(it)}\n")
    n_users = len(users_sorted)

    # 2. item text features without the PAD row
    itm_emb = text[1:].astype(np.float32)
    pickle.dump(itm_emb, open(os.path.join(handled, "itm_emb_np.pkl"), "wb"))

    # 3. PCA initialisation of the ID view
    comp = pca_coords(itm_emb, pca_dim)
    pickle.dump(comp, open(os.path.join(handled, f"pca{pca_dim}_itm_emb_np.pkl"), "wb"))

    # 4. similar users from the training histories
    user_emb = np.zeros((n_users, text.shape[1]), dtype=np.float32)
    text_n = l2norm(text, axis=1)
    for idx, u in enumerate(users_sorted):
        seq = sequences[u]
        hist = seq[:-2] if len(seq) >= 3 else seq
        if len(hist) == 0:
            hist = seq
        user_emb[idx] = text_n[np.asarray(hist, dtype=np.int64)].mean(axis=0)
    user_emb = l2norm(user_emb, axis=1)
    sim = similar_users(user_emb, sim_k)
    pickle.dump(sim, open(os.path.join(handled, f"sim_user_{sim_k}.pkl"), "wb"))

    print(f"users={n_users} items={n_items} llm_dim={text.shape[1]} pca_dim={pca_dim} sim_k={sim_k}")
    print(f"written to {handled}")
    return handled


def main(argv=None):
    ap = config_parser(__doc__)
    ap.add_argument("--dataset", required=True, choices=sorted(LLM_ESR_NAME))
    ap.add_argument("--processed_root", default="data/processed")
    ap.add_argument("--work_dir", default="baselines/work/llm_esr")
    ap.add_argument("--sim_k", type=int, default=100)
    ap.add_argument("--pca_dim", type=int, default=64)
    # keys of the training config that this script ignores, so the same YAML can be passed
    for k in ("seed", "seeds", "train_batch_size", "lr", "num_train_epochs", "patience", "hidden_size",
              "max_len", "num_workers", "user_sim_func", "alpha", "causal", "ce_loss", "use_cross_att",
              "freeze", "device", "mem_frac"):
        ap.add_argument(f"--{k}", default=None, help=argparse_suppress())
    a = parse_with_config(ap, argv)
    src = resolve(a.processed_root) / processed_name(a.dataset)
    handled = resolve(a.work_dir) / "data" / LLM_ESR_NAME[a.dataset] / "handled"
    build(str(src), str(handled), sim_k=a.sim_k, pca_dim=a.pca_dim)


def argparse_suppress():
    import argparse
    return argparse.SUPPRESS


if __name__ == "__main__":
    main()

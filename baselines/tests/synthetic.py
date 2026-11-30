"""A tiny synthetic benchmark dataset in the GRAFT atomic-file layout (CPU tests only)."""
import os

import numpy as np

HEADER = "user_id:token\titem_id_list:token_seq\tinterval_list:float_seq\titem_id:token\ttimestamp:float\n"


def write_dataset(root, name="toy", n_users=40, n_items=30, seed=0, dim=256):
    """Write <root>/<name>/<name>.{train,valid,test}.inter and the side tables the baselines read.

    Items are our ids 1..n_items. Each user has 6-12 interactions; the last is test, the
    second-to-last validation, and every training prefix is a training row (max 50).
    Side tables: vlm_emb_recbole.npy (internal-id order), rb2our_itemid.npy, our2rb_itemid.npy,
    <name>.feat1CLS (our-id order), trans_{nbr,cnt}_recbole.npy (internal-id order).
    """
    rng = np.random.default_rng(seed)
    d = os.path.join(root, name)
    os.makedirs(d, exist_ok=True)
    seqs = {u: list(rng.integers(1, n_items + 1, size=int(rng.integers(6, 13)))) for u in range(1, n_users + 1)}
    files = {k: open(os.path.join(d, f"{name}.{k}.inter"), "w") for k in ("train", "valid", "test")}
    for f in files.values():
        f.write(HEADER)
    for u, s in seqs.items():
        for t in range(1, len(s) - 2):
            hist = s[:t][-50:]
            files["train"].write(f"{u}\t{' '.join(map(str, hist))}\t{' '.join(['0'] * len(hist))}\t{s[t]}\t{t}\n")
        for k, t in (("valid", len(s) - 2), ("test", len(s) - 1)):
            hist = s[:t][-50:]
            files[k].write(f"{u}\t{' '.join(map(str, hist))}\t{' '.join(['0'] * len(hist))}\t{s[t]}\t{t}\n")
    for f in files.values():
        f.close()
    # RecBole numbers item tokens in first-seen order over train, valid, test (history then target).
    order = []
    seen = set()
    for k in ("train", "valid", "test"):
        with open(os.path.join(d, f"{name}.{k}.inter")) as fh:
            next(fh)
            for line in fh:
                _, hist, _, tgt, _ = line.rstrip("\n").split("\t")
                for tok in hist.split() + [tgt]:
                    if tok not in seen:
                        seen.add(tok)
                        order.append(int(tok))
    item_num = len(order) + 1
    rb2our = np.zeros(item_num, dtype=np.int64)
    rb2our[1:] = order
    our2rb = -np.ones(n_items + 1, dtype=np.int64)
    our2rb[0] = 0
    our2rb[rb2our[1:]] = np.arange(1, item_num)
    vlm = rng.standard_normal((item_num, 3, dim)).astype(np.float32)
    vlm[0] = 0
    np.save(os.path.join(d, "vlm_emb_recbole.npy"), vlm)
    np.save(os.path.join(d, "rb2our_itemid.npy"), rb2our)
    np.save(os.path.join(d, "our2rb_itemid.npy"), our2rb)
    feat = np.zeros((int(rb2our.max()) + 1, dim), dtype=np.float32)
    feat[rb2our[1:]] = vlm[1:, 0]
    feat.tofile(os.path.join(d, f"{name}.feat1CLS"))
    nbr = np.zeros((item_num, 20), dtype=np.int64)
    cnt = np.zeros((item_num, 20), dtype=np.float32)
    nbr[1:, :5] = rng.integers(1, item_num, size=(item_num - 1, 5))
    cnt[1:, :5] = rng.integers(1, 5, size=(item_num - 1, 5))
    np.save(os.path.join(d, "trans_nbr_recbole.npy"), nbr)
    np.save(os.path.join(d, "trans_cnt_recbole.npy"), cnt)
    return d, item_num

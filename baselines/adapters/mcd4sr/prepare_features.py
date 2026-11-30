"""Export the shared frozen text/image channels in the row order MCD4SR reads (CPU).

MCD4SR looks an item up by (atomic-file item token - 1), i.e. by our item id - 1, while
dataset/<ds>/vlm_emb_recbole.npy rows are RecBole internal ids. Rows are therefore
re-ordered with rb2our_itemid.npy: output row k = item k+1. (An earlier export wrote the
rows in RecBole internal order, which amounts to a random permutation of the features;
only this aligned version is released.) Channel 0 = text, channel 1 = image, 256-d.

Writes <work_dir>/features/<recbole_name>/{text_feat.pt,image_feat.pt,ADAPTATION_MANIFEST.json}.

  python -m baselines.adapters.mcd4sr.prepare_features --dataset beauty
"""
import hashlib
import json

import numpy as np

from baselines.adapters.common import config_parser, parse_with_config, recbole_name, resolve, DATASETS


def digest(path):
    value = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def our_order(bank_recbole, rb2our):
    """(n_items, 2, D) float32 with row k = our item k+1, from rows indexed by RecBole id."""
    n_items = bank_recbole.shape[0] - 1
    assert sorted(np.asarray(rb2our[1:]).tolist()) == list(range(1, n_items + 1)), "rb2our is not a permutation"
    out = np.zeros((n_items, 2, bank_recbole.shape[2]), dtype=np.float32)
    out[np.asarray(rb2our[1:]) - 1] = np.asarray(bank_recbole[1:, :2, :], dtype=np.float32)
    return out


def export(data_root, work_dir, dataset):
    import torch

    rb = recbole_name(dataset)
    src = resolve(data_root) / rb
    array = np.load(src / "vlm_emb_recbole.npy", mmap_mode="r")
    if array.ndim != 3 or array.shape[1] < 2 or array.shape[2] != 256:
        raise RuntimeError(f"unexpected feature shape: {src / 'vlm_emb_recbole.npy'} {array.shape}")
    feats = our_order(array, np.load(src / "rb2our_itemid.npy"))
    target = resolve(work_dir) / "features" / rb
    target.mkdir(parents=True, exist_ok=True)
    torch.save(torch.from_numpy(feats[:, 0, :].copy()), target / "text_feat.pt")
    torch.save(torch.from_numpy(feats[:, 1, :].copy()), target / "image_feat.pt")
    manifest = {"dataset": rb, "source": f"dataset/{rb}/vlm_emb_recbole.npy", "source_shape": list(array.shape),
                "num_items": int(array.shape[0] - 1), "row_order": "our item id - 1",
                "text_channel": 0, "image_channel": 1, "feature_dim": 256,
                "text_sha256": digest(target / "text_feat.pt"), "image_sha256": digest(target / "image_feat.pt")}
    (target / "ADAPTATION_MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, sort_keys=True))
    return target


def main(argv=None):
    from baselines.adapters.mcd4sr.train import add_train_args

    ap = config_parser(__doc__)
    add_train_args(ap)  # accept the whole training config
    a = parse_with_config(ap, argv)
    export(a.data_root, a.work_dir, a.dataset)


if __name__ == "__main__":
    main()

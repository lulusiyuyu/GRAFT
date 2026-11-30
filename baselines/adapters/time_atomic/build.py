"""Shared pre-split atomic files plus per-position timestamps, for the time-aware
baselines ATHWE and TMMSRec (CPU only).

The shared benchmark files dataset/<name>/<name>.{train,valid,test}.inter (written by
data_prep/build_atomic.py) hold the history (item_id_list), a time-gap bucket list, the
target and the target timestamp, but not the raw timestamp of each history item. This
script regenerates every row from the same sources (sequences.json, timestamps.json),
asserts that user, item_id_list, item_id and timestamp equal the shared files row by
row, and writes a copy with the bucket column replaced by

    timestamp_list:float_seq   raw timestamps of the history items (same clip as item_id_list)

to <out_root>/<name>/<name>.{train,valid,test}.inter. Amazon timestamps are
unixReviewTime (seconds, day resolution). MicroLens has none: its timestamps.json holds
ordinal positions 1, 2, 3, ..., as in the shared files.

  python -m baselines.adapters.time_atomic.build --datasets beauty toys games home microlens
"""
from __future__ import annotations

import argparse
import json
import os

from baselines.adapters.common import DATASETS, processed_name, recbole_name, resolve

MAX_LEN = 50
SHARED_HEADER = ["user_id:token", "item_id_list:token_seq", "interval_list:float_seq",
                 "item_id:token", "timestamp:float"]
OUT_HEADER = "user_id:token\titem_id_list:token_seq\ttimestamp_list:float_seq\titem_id:token\ttimestamp:float\n"


def fmt_ts(x) -> str:
    x = float(x)
    return str(int(x)) if x.is_integer() else repr(x)


def clip(x, max_len=MAX_LEN):
    return x[-max_len:] if len(x) > max_len else x


def build_rows(seqs: dict, tss: dict, max_len=MAX_LEN):
    """Leave-one-out rows per user (users in numeric order):
    train: every prefix of items[:n-2] -> next item; valid: items[:n-2] -> items[n-2];
    test: items[:n-1] -> items[n-1]. Each row: (user, hist, hist_ts, target, target_ts)."""
    rows = {"train": [], "valid": [], "test": []}
    for u in sorted(seqs, key=int):
        items, ts = list(seqs[u]), list(tss[u])
        assert len(items) == len(ts), u
        n = len(items)
        for t in range(1, n - 2):
            rows["train"].append((u, clip(items[:t], max_len), clip(ts[:t], max_len), items[t], ts[t]))
        rows["valid"].append((u, clip(items[: n - 2], max_len), clip(ts[: n - 2], max_len), items[n - 2], ts[n - 2]))
        rows["test"].append((u, clip(items[: n - 1], max_len), clip(ts[: n - 1], max_len), items[n - 1], ts[n - 1]))
    return rows


def format_row(row) -> str:
    u, h, th, tgt, tts = row
    return f"{u}\t{' '.join(map(str, h))}\t{' '.join(fmt_ts(x) for x in th)}\t{tgt}\t{fmt_ts(tts)}\n"


def check_against_shared(shared_file, rows, tag=""):
    with open(shared_file) as f:
        header = next(f).rstrip("\n").split("\t")
        assert header == SHARED_HEADER, header
        k = -1
        for k, line in enumerate(f):
            p = line.rstrip("\n").split("\t")
            u, h, _th, tgt, tts = rows[k]
            assert p[0] == u and p[1] == " ".join(map(str, h)) and p[3] == str(tgt) \
                and int(float(p[4])) == int(tts), (tag, k, p, rows[k])
        assert k + 1 == len(rows), (tag, k + 1, len(rows))


def build(dataset, processed_root, data_root, out_root, max_len=MAX_LEN):
    name = recbole_name(dataset)
    src = resolve(processed_root) / processed_name(dataset)
    seqs = json.loads((src / "sequences.json").read_text())
    tss = json.loads((src / "timestamps.json").read_text())
    shared = resolve(data_root) / name
    out = resolve(out_root) / name
    out.mkdir(parents=True, exist_ok=True)
    rows = build_rows(seqs, tss, max_len)
    summary = {}
    for split, rr in rows.items():
        check_against_shared(shared / f"{name}.{split}.inter", rr, f"{name}.{split}")
        path = out / f"{name}.{split}.inter"
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w") as f:
            f.write(OUT_HEADER)
            for r in rr:
                f.write(format_row(r))
        os.replace(tmp, path)
        summary[split] = len(rr)
    print(name, "rows identical to the shared atomic files;", summary, "->", out, flush=True)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["beauty", "toys", "games", "home", "microlens"],
                    choices=sorted(DATASETS))
    ap.add_argument("--processed_root", default="data/processed")
    ap.add_argument("--data_root", default="dataset", help="shared RecBole atomic files")
    ap.add_argument("--out_root", default="baselines/work/time_atomic")
    a = ap.parse_args(argv)
    for ds in a.datasets:
        build(ds, a.processed_root, a.data_root, a.out_root)


if __name__ == "__main__":
    main()

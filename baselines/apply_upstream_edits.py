"""Apply GRAFT's changes to a locally downloaded, pinned baseline checkout."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def apply_edits(checkout, plan):
    updates = []
    for relative_path, change in plan.items():
        path = checkout / relative_path
        old = path.read_text(encoding="utf-8") if path.is_file() else None
        current = digest(old) if old is not None else None
        if current == change["after"]:
            continue
        if current != change["before"]:
            raise ValueError(f"{relative_path}: expected the pinned upstream file or the already adapted file")
        lines = (old or "").splitlines(keepends=True)
        for start, stop, replacement in reversed(change["edits"]):
            lines[start:stop] = replacement
        new = "".join(lines)
        if digest(new) != change["after"]:
            raise ValueError(f"{relative_path}: adapted file checksum did not match")
        updates.append((path, new))

    for path, new in updates:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(new, encoding="utf-8", newline="\n")
    return len(updates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("plan", type=Path)
    args = parser.parse_args()
    try:
        with args.plan.open(encoding="utf-8") as stream:
            changed = apply_edits(args.checkout, json.load(stream))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"   verified local adaptations ({changed} files updated)")

"""Exercise template assignment at dataset scale using GRAM user rows, without weights.

Only split names, input file checksums and aggregate counts leave this process.
The two synthetic template banks have the sizes of OneRec and LCRec. This is
an assignment test, not a model run or a reconstruction of historical prompts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

from genrec.data.eval_prompts import EvaluationPrompts


def replay(users, split, phase, n_templates):
    spec = EvaluationPrompts(tuple(map(str, range(n_templates))))

    def assign(uid):
        return spec.assign(uid, split, phase, "leave_one_out")

    keyed = {uid: assign(uid) for uid in users}
    if not users or len(keyed) != len(users):
        raise ValueError(f"expected distinct, nonempty users in {split}")
    changes = sum(keyed[uid] != assign(uid) for i in range(4) for uid in reversed(users[i::4]))
    if changes:
        raise ValueError("template assignment changed when the traversal order changed")
    # Reference draws are intentionally independent. They do not replay archived workers.
    a, b = random.Random(42), random.Random(43)
    independent = sum(a.randrange(n_templates) != b.randrange(n_templates) for _ in users)
    counts = [0] * n_templates
    for t in keyed.values():
        counts[t] += 1
    return {
        "split": split,
        "phase": phase,
        "n": len(users),
        "templates": n_templates,
        "replay_changes": changes,
        "iid_control_changes": independent,
        "template_counts": counts,
    }


def audit(root):
    rows, digests = [], {}
    for split in ("Beauty", "Sports", "Toys"):
        f = root / split / "user_sequence.txt"
        digests[split] = hashlib.sha256(f.read_bytes()).hexdigest()
        with f.open() as stream:
            users = [line.split(None, 1)[0] for line in stream if line.strip()]
        for phase in ("valid", "test"):
            for k in (5, 17):
                rows.append(replay(users, split.lower(), phase, k))
    return {"input_sha256": digests, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("dataset/gram"))
    report = audit(parser.parse_args().root)
    json.dump(report, sys.stdout, sort_keys=True, indent=2)
    print()

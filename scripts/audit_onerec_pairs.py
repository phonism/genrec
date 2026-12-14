"""Paired OneRec audit, with separate handling for the fixed October archive.

The default replays the checked-in tables. Pass --mirrors out to verify their
raw result files as well. Pass --runs ROOT... for strict checks on new runs.
All deltas are percentage points, selected pipeline minus standalone SFT.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics
import sys
from pathlib import Path

try:
    from .validate_matrix_results import find_results, validate_payload
except ImportError:
    from validate_matrix_results import find_results, validate_payload

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("Recall@1", "Recall@5", "Recall@10", "NDCG@5", "NDCG@10")
SFT, RL = "onerec_sft", "onerec_grpo"
SPLITS = ("beauty", "sports", "toys", "home")
PROTOCOLS = ("leave_one_out", "global_temporal")
SEEDS = (42, 43, 44)
MATCH = (
    "evaluation_protocol",
    "max_seq_len",
    "max_length",
    "eval_batch_size",
    "eval_beam_width",
    "max_eval_samples",
    "num_codebooks",
    "codebook_size",
    "mixed_precision_type",
    "amp",
    "split_batches",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def score(value):
    require(type(value) in (int, float) and 0 <= value <= 1, f"invalid score {value!r}")
    return value


def manifest_check(manifest):
    """Reject partial or edited input fingerprints when claiming a paired replay."""
    require(isinstance(manifest, dict), "a matched prompt manifest is required")
    body = dict(manifest)
    digest = body.pop("sha256", None)
    raw = (
        json.dumps(body, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n"
    ).encode()
    require(hashlib.sha256(raw).hexdigest() == digest, "prompt manifest digest mismatch")
    for phase in ("valid", "test"):
        counts = body[phase]["template_counts"]
        require(
            len(counts) == body["n_templates"]
            and all(type(v) is int and v >= 0 for v in counts)
            and sum(counts) == body[phase]["n"] > 0,
            "missing or inconsistent evaluation sample counts",
        )
        require(len(bytes.fromhex(body[phase]["rows_sha256"])) == 32, "bad row digest")
    for key in ("templates_sha256", "catalog_sha256"):
        require(len(bytes.fromhex(body[key])) == 32, f"bad {key}")


def raw_pair(a, b, *, legacy=False):
    """Validate the SFT-to-RL link without opening weights or inferring causality."""
    for record, model in ((a, SFT), (b, RL)):
        errors = validate_payload(record)
        require(not errors, f"invalid {model} record: {errors}")
        require(
            record["model"] == model and record["seed"] == record["config"]["seed"],
            "model or seed mismatch",
        )
        for name in METRICS:
            score(record["metrics"][name])
    ca, cb = a["config"], b["config"]
    ea, eb = a["extra"], b["extra"]
    for key in ("split", "seed", "source_bundle_sha256"):
        require(a[key] == b[key], f"SFT and GRPO differ in {key}")
    for key in MATCH:
        require(ca[key] == cb[key], f"SFT and GRPO differ in {key}")
    expected = Path(ca["save_dir_root"]) / "checkpoint_best"
    require(Path(cb["sft_checkpoint_path"]) == expected, "SFT checkpoint path mismatch")
    require(eb["test_policy"] == "one_shot_after_validation_selection", "unexpected test policy")
    chosen = eb["best_epoch"]
    require(type(chosen) is int and -1 <= chosen < cb["epochs"], "bad selected epoch")
    if not legacy:
        policy = ca.get("eval_prompts")
        manifest_check(policy)
        require(policy == cb.get("eval_prompts"), "unmatched evaluation inputs")
        require(
            policy["split"] == a["split"]
            and policy["protocol"] == ca["evaluation_protocol"]
            and policy["beam_width"] == ca["eval_beam_width"]
            and policy["max_length"] == ca["max_length"],
            "manifest/config mismatch",
        )
        candidates = eb["validation_candidates"]
        require(
            type(cb["eval_every_epoch"]) is int and cb["eval_every_epoch"] > 0,
            "invalid validation interval",
        )
        epochs = [-1, *range(cb["eval_every_epoch"] - 1, cb["epochs"], cb["eval_every_epoch"])]
        require([c["epoch"] for c in candidates] == epochs, "incomplete validation trace")
        best = max(candidates, key=lambda c: score(c["Recall@10"]))
        require(
            chosen == best["epoch"] and best["Recall@10"] == eb["best_valid_recall@10"],
            "selection disagrees with strict validation improvement",
        )
        start = score(candidates[0]["Recall@10"])
        require(
            math.isclose(start, score(ea["best_valid_recall@10"]), abs_tol=1e-12, rel_tol=0),
            "starting policy failed the validation replay",
        )
        if chosen == -1:
            for name in METRICS:
                require(
                    math.isclose(a["metrics"][name], b["metrics"][name], abs_tol=1e-12, rel_tol=0),
                    f"same-policy drift in {name}",
                )
    return {
        "checkpoint_path_matches": True,
        "sft_valid": score(ea["best_valid_recall@10"]),
        "selected_valid": score(eb["best_valid_recall@10"]),
        "sft_sid_recall10": score(ea["sid_reference_metrics"]["Recall@10"]),
        "selected_sid_recall10": score(eb["sid_reference_metrics"]["Recall@10"]),
        "reward": cb["reward_type"],
        "group_size": cb["num_generations"],
        "temperature": cb["temperature"],
        "beam_rollouts": cb["use_beam_search"],
    }


def archive_records(mirrors=None, root=ROOT, *, suffix_only=False):
    all_records = []
    for collection in ("ablations",) if suffix_only else ("matrix", "home"):
        source = root / "results" / f"{collection}_20261022.csv"
        with source.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                model = row["model"]
                if model not in (SFT, RL) or (suffix_only and model != SFT):
                    continue
                recipe = "v2b_3sid" + ("_validation_selected" if model == RL else "")
                if suffix_only:
                    recipe = "v2b_4sid_suffix_trie"
                require(
                    row["recipe"] == recipe
                    and row["evaluation_level"] == "item"
                    and row["max_seq_len"] == "50",
                    f"unexpected archive recipe: {row['result_path']}",
                )
                require((collection == "home") == (row["split"] == "home"), "wrong archive")
                raw = None
                if mirrors is not None:
                    suffix = Path(row["split"]) / f"seed{row['seed']}" / "results.json"
                    if collection == "home":
                        path = (
                            mirrors / "home_extension_20261022" / row["protocol"] / model / suffix
                        )
                    else:
                        directory = "ablations" if suffix_only else "primary"
                        path = (
                            mirrors
                            / "matrix_20261022"
                            / directory
                            / model
                            / row["split"]
                            / row["protocol"]
                            / suffix.parent.name
                            / "results.json"
                        )
                    data = path.read_bytes()
                    require(
                        hashlib.sha256(data).hexdigest() == row["result_sha256"],
                        f"bad hash: {path}",
                    )
                    raw = json.loads(data)
                    require(
                        raw["model"] == model
                        and raw["split"] == row["split"]
                        and raw["seed"] == int(row["seed"])
                        and raw["config"]["evaluation_protocol"] == row["protocol"]
                        and raw["source_bundle_sha256"] == row["source_bundle_sha256"]
                        and raw["extra"]["best_epoch"] == int(row["best_epoch"])
                        and all(raw["metrics"][m] == float(row[m]) for m in METRICS),
                        f"archive fields disagree: {path}",
                    )
                all_records.append(
                    {
                        "key": (row["split"], row["protocol"], int(row["seed"])),
                        "model": model,
                        "source": row["source_bundle_sha256"],
                        "result_sha256": row["result_sha256"],
                        "metrics": {m: score(float(row[m])) for m in METRICS},
                        "epoch": int(row["best_epoch"]),
                        "raw": raw,
                    }
                )
    return all_records


def suffix_ablation(records, suffix_records):
    """Audit the separate three-seed Beauty LOO experiment without pooling it."""
    expected = {("beauty", "leave_one_out", seed) for seed in SEEDS}

    def index(rows):
        require(
            len(rows) == len(expected) and {r["key"] for r in rows} == expected,
            "expected one Beauty LOO suffix pair per seed",
        )
        return {r["key"]: r for r in rows}

    base = index([r for r in records if r["key"] in expected and r["model"] == SFT])
    suffix = index(suffix_records)
    pairs = []
    for key in sorted(expected):
        a, b = base[key], suffix[key]
        require(a["source"] == b["source"], "ablation uses different source bundles")
        pair = {
            "seed": key[2],
            "three_codes": a["metrics"],
            "four_codes": b["metrics"],
            "three_sha256": a["result_sha256"],
            "four_sha256": b["result_sha256"],
            "delta_pp": {m: 100 * (b["metrics"][m] - a["metrics"][m]) for m in METRICS},
        }
        if a["raw"] is not None:
            ca, cb = (r["raw"]["config"] for r in (a, b))
            require(
                ca["num_codebooks"] == 3 and cb["num_codebooks"] == 4,
                "unexpected suffix codebook counts",
            )
            keys = (ca.keys() | cb.keys()) - {"num_codebooks", "save_dir_root", "wandb_project"}
            require(all(ca[k] == cb[k] for k in keys), "ablation configuration mismatch")
            for name, row in (("three", a), ("four", b)):
                pair[name + "_sid_recall10"] = score(
                    row["raw"]["extra"]["sid_reference_metrics"]["Recall@10"]
                )
        pairs.append(pair)
    return {
        "mode": "beauty_leave_one_out_suffix",
        "raw_files_verified": 2 * sum("three_sid_recall10" in pair for pair in pairs),
        "summary": summary(pairs),
        "pairs": pairs,
    }


def run_records(roots):
    records = []
    for path in find_results(roots):
        blob = Path(path).read_bytes()
        run = json.loads(blob)
        if run.get("model") not in (SFT, RL):
            continue
        records.append(
            {
                "key": (run["split"], run["config"]["evaluation_protocol"], run["seed"]),
                "model": run["model"],
                "source": run["source_bundle_sha256"],
                "result_sha256": hashlib.sha256(blob).hexdigest(),
                "metrics": run["metrics"],
                "epoch": run["extra"]["best_epoch"],
                "raw": run,
            }
        )
    return records


def pair_records(records, *, legacy):
    groups = {}
    for row in records:
        pair = groups.setdefault(row["key"], {})
        require(row["model"] not in pair, f"duplicate cell: {row['key']}, {row['model']}")
        pair[row["model"]] = row
    require(groups, "no OneRec records")
    if legacy:
        require(
            set(groups) == set(itertools.product(SPLITS, PROTOCOLS, SEEDS)),
            "expected all 24 archive pairs",
        )
    pairs = []
    for key, group in sorted(groups.items()):
        require(set(group) == {SFT, RL}, f"incomplete pair: {key}")
        a, b = group[SFT], group[RL]
        require(a["source"] == b["source"], f"source-bundle mismatch: {key}")
        require(a["epoch"] >= 0 and b["epoch"] >= -1, f"bad epoch in {key}")
        pair = {
            "split": key[0],
            "protocol": key[1],
            "seed": key[2],
            "grpo_epoch": b["epoch"],
            "sft_epoch": a["epoch"],
            "sft": {m: a["metrics"][m] for m in METRICS},
            "selected": {m: b["metrics"][m] for m in METRICS},
            "sft_sha256": a["result_sha256"],
            "selected_sha256": b["result_sha256"],
            "delta_pp": {m: 100 * (b["metrics"][m] - a["metrics"][m]) for m in METRICS},
        }
        if a["raw"] is not None or not legacy:
            pair.update(raw_pair(a["raw"], b["raw"], legacy=legacy))
            if not legacy:
                pair["prompt_sha256"] = a["raw"]["config"]["eval_prompts"]["sha256"]
        pairs.append(pair)
    return pairs


def summary(pairs):
    if not pairs:
        return {"n": 0}
    result = {"n": len(pairs)}
    for name in METRICS:
        values = [pair["delta_pp"][name] for pair in pairs]
        result[name] = {
            "mean_pp": statistics.fmean(values),
            "mean_abs_pp": statistics.fmean(map(abs, values)),
            "min_pp": min(values),
            "max_pp": max(values),
            "positive": sum(d > 0 for d in values),
            "negative": sum(d < 0 for d in values),
            "equal": sum(d == 0 for d in values),
        }
    return result


def analyze(pairs, *, legacy):
    same = [p for p in pairs if p["grpo_epoch"] == -1]
    changed = [p for p in pairs if p["grpo_epoch"] != -1]
    out = {
        "mode": "archive" if legacy else "matched",
        "raw_files_verified": 2 * sum(p.get("checkpoint_path_matches", False) for p in pairs),
        "all": summary(pairs),
        "sft_fallback": summary(same),
        "rl_selected": summary(changed),
        "cell_means": {},
        # Arithmetic sensitivity check. No drift correction is inferred.
        "if_fallback_delta_were_zero_pp": {
            m: math.fsum(p["delta_pp"][m] for p in changed) / len(pairs) for m in METRICS
        },
        "pairs": pairs,
    }
    for (split, protocol), rows in itertools.groupby(
        pairs, key=lambda p: (p["split"], p["protocol"])
    ):
        group = list(rows)
        out["cell_means"][f"{split}/{protocol}"] = {
            "n": len(group),
            "fallback_n": sum(p["grpo_epoch"] == -1 for p in group),
            "delta_pp": {m: statistics.fmean(p["delta_pp"][m] for p in group) for m in METRICS},
        }
    if same and all("sft_valid" in p for p in same):
        diffs = [100 * (p["selected_valid"] - p["sft_valid"]) for p in same]
        out["fallback_valid_recall10"] = {
            "n": len(diffs),
            "nonzero": sum(d != 0 for d in diffs),
            "mean_abs_pp": statistics.fmean(map(abs, diffs)),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--mirrors", type=Path, help="Root of archived raw mirrors, usually out")
    group.add_argument(
        "--runs", type=Path, nargs="+", help="Matching current SFT and GRPO result roots"
    )
    parser.add_argument(
        "--suffix", action="store_true", help="Only the separate Beauty SFT ablation"
    )
    parser.add_argument(
        "--json", action="store_true", help="Emit all matched records and diagnostics"
    )
    args = parser.parse_args()
    if args.suffix and args.runs:
        parser.error("--suffix is only available for the published archives")
    try:
        rows = run_records(args.runs) if args.runs else archive_records(args.mirrors)
        pairs = pair_records(rows, legacy=not args.runs)
        if args.suffix:
            report = suffix_ablation(rows, archive_records(args.mirrors, suffix_only=True))
        else:
            report = analyze(pairs, legacy=not args.runs)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    if args.json:
        json.dump(report, sys.stdout, indent=2, sort_keys=True, allow_nan=False)
        print()
        return
    print(f"{report['mode']}  |  {report['raw_files_verified']} raw records checked")
    print("subset             n    ΔR@1      ΔR@5     ΔR@10    ΔN@5      ΔN@10     abs(ΔR@10)")
    for name in ("summary",) if args.suffix else ("all", "sft_fallback", "rl_selected"):
        row = report[name]
        if row["n"]:
            values = " ".join(f"{row[m]['mean_pp']:+9.5f}" for m in METRICS)
            print(f"{name:16} {row['n']:3d}{values}  {row['Recall@10']['mean_abs_pp']:.5f}")
    if args.suffix:
        print("Beauty leave-one-out only. Four minus three SID codes, percentage points.")
        return
    print("Units are percentage points. A fallback is a same-policy control.")
    if not args.runs:
        print("The archive has no per-query prompt receipts. These differences do not isolate RL.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Derive the PPU CI test cases from the native pr-test.yml matrix.

The native workflow matrix is the single source of truth: this script only
parses it, dedups cases with the same rule as the PPU UT inventory, annotates
each case with its expected outcome from known_failures.txt, and emits compact
matrices for GitHub Actions.

Dedup keys:
  CPU (num_gpus == 0): test_file
  GPU (num_gpus > 0) : (test_file, test_args, use_deepep, use_fp8_rollout,
                        enable_eval)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

DEFAULT_WORKFLOW = Path(__file__).resolve().parents[2] / "workflows" / "pr-test.yml"
DEFAULT_KNOWN = Path(__file__).resolve().with_name("known_failures.txt")

GPU_GROUPS = (
    "e2e-test-sglang-config",
    "e2e-test-megatron",
    "e2e-test-precision",
    "e2e-test-ckpt",
)

# Phase-2 set (large models / special configs), 10 cases, kept in sync with
# ppu-ut-20261215/scripts/gen_inventory.py for inventory comparison.
PHASE2 = {
    ("test_qwen3_30B_A3B.py", ""),
    ("test_qwen3_30B_A3B_r3.py", ""),
    ("test_qwen3_30B_A3B_training_recovery.py", ""),
    ("test_qwen3.6_35B_A3B_pd_mooncake.py", ""),
    ("test_moonlight_16B_A3B.py", ""),
    ("test_moonlight_16B_A3B_r3.py", ""),
    ("test_mimo_7B_mtp_only_grad.py", ""),
    ("test_glm4.7_30B_A3B_pd_mooncake.py", ""),
    ("test_glm52_6layer_deterministic_e2e.py", ""),
    ("test_glm52_layerwise_zero_e2e.py", ""),
}

VALID_CATEGORIES = {"known1", "known2", "border"}


def slug(args: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", args).strip("_")
    return s or "default"


def load_known_failures(path: Path) -> dict[str, str]:
    known: dict[str, str] = {}
    if not path.is_file():
        return known
    for lineno, raw in enumerate(path.read_text().splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            parts = line.split()
        if len(parts) < 2:
            raise SystemExit(f"{path}:{lineno}: malformed known_failures line: {raw!r}")
        test_file, category = parts[0], parts[1]
        if category not in VALID_CATEGORIES:
            raise SystemExit(f"{path}:{lineno}: unknown category {category!r}")
        if test_file in known and known[test_file] != category:
            raise SystemExit(
                f"{path}:{lineno}: conflicting categories for {test_file}: " f"{known[test_file]} vs {category}"
            )
        known[test_file] = category
    return known


def parse_workflow_cases(workflow: Path, known: dict[str, str]) -> list[dict]:
    txt = workflow.read_text()
    cpu: dict[str, dict] = {}
    gpu: dict[tuple, dict] = {}

    for blk in re.split(r"\n  (?=[a-z0-9-]+:\n)", txt):
        m = re.match(r"\s*([a-z0-9-]+):", blk)
        job = m.group(1) if m else "?"
        for mm in re.finditer(r"info:\s*(\[.*?\n          \])", blk, re.S):
            for i in json.loads(mm.group(1)):
                tfile = i["test_file"]
                args = i.get("test_args", "")
                deepep = str(i.get("use_deepep", "0"))
                fp8 = str(i.get("use_fp8_rollout", "0"))
                eval_ = str(i.get("enable_eval", "1"))
                straw = bool(i.get("straw"))
                key = (tfile, args, deepep, fp8, eval_)
                if i.get("num_gpus", 0) == 0:
                    if tfile not in cpu:
                        cpu[tfile] = {
                            "id": "cpu__" + Path(tfile).stem,
                            "phase": "phase0",
                            "job": job,
                            "jobs": [job],
                            "test_file": tfile,
                            "num_gpus": 0,
                            "test_args": args,
                            "straw": straw,
                            "use_deepep": deepep,
                            "use_fp8_rollout": fp8,
                            "enable_eval": eval_,
                        }
                    else:
                        cpu[tfile]["straw"] = cpu[tfile]["straw"] or straw
                        if job not in cpu[tfile]["jobs"]:
                            cpu[tfile]["jobs"].append(job)
                else:
                    if key not in gpu:
                        phase = "phase2" if (tfile, args) in PHASE2 else "phase1"
                        gpu[key] = {
                            "id": f"{Path(tfile).stem}__{slug(args)}",
                            "phase": phase,
                            "job": job,
                            "jobs": [job],
                            "test_file": tfile,
                            "num_gpus": i["num_gpus"],
                            "test_args": args,
                            "straw": straw,
                            "use_deepep": deepep,
                            "use_fp8_rollout": fp8,
                            "enable_eval": eval_,
                        }
                    elif job not in gpu[key]["jobs"]:
                        gpu[key]["jobs"].append(job)

    items = list(cpu.values()) + sorted(gpu.values(), key=lambda x: x["id"])
    seen_ids: set[str] = set()
    for it in items:
        expect = known.get(it["test_file"], "pass")
        it["expect"] = expect
        if it["id"] in seen_ids:
            raise SystemExit(f"duplicate case id derived from workflow: {it['id']}")
        seen_ids.add(it["id"])
    return items


def select_cases(items: list[dict], job: str) -> list[dict]:
    if job == "all":
        return list(items)
    if job == "cpu":
        return [x for x in items if x["num_gpus"] == 0]
    if job in GPU_GROUPS:
        # Membership in `jobs` mirrors the native label behavior: a case that
        # appears under several native jobs (e.g. ckpt cases inside megatron)
        # runs for each matching group label, just as in the native workflow.
        sel = [x for x in items if x["num_gpus"] > 0 and job in x["jobs"]]
        return sorted(sel, key=lambda x: x["id"])
    raise SystemExit(f"unknown job {job!r}; expected cpu, all, or one of {', '.join(GPU_GROUPS)}")


def emit(cases: list[dict], fmt: str) -> str:
    if fmt == "json":
        return json.dumps(cases, indent=1, ensure_ascii=False)
    if fmt == "matrix":
        return json.dumps({"include": cases}, separators=(",", ":"), ensure_ascii=False)
    if fmt == "tsv":
        # test_args is last: it is the only field that may be empty.
        rows = []
        for c in cases:
            rows.append(
                "\t".join(
                    [
                        c["id"],
                        c["test_file"],
                        str(c["num_gpus"]),
                        "true" if c["straw"] else "false",
                        c["use_deepep"],
                        c["use_fp8_rollout"],
                        c["enable_eval"],
                        c["expect"],
                        c.get("test_args", ""),
                    ]
                )
            )
        return "\n".join(rows)
    raise SystemExit(f"unknown format {fmt!r}")


def summarize(items: list[dict]) -> int:
    from collections import Counter

    cpu = [x for x in items if x["num_gpus"] == 0]
    gpu = [x for x in items if x["num_gpus"] > 0]
    print(f"total={len(items)} cpu={len(cpu)} gpu={len(gpu)}")
    print("by first-seen job:", dict(Counter(x["job"] for x in items)))
    print("expect:", dict(Counter(x["expect"] for x in items)))
    for group in GPU_GROUPS:
        print(f"gpu group {group}: {sum(1 for x in gpu if group in x['jobs'])}")
    return 0


def compare_inventory(items: list[dict], inventory: Path) -> int:
    inv = json.loads(inventory.read_text())
    by_id = {x["id"]: x for x in inv}
    cur = {x["id"]: x for x in items}
    errors: list[str] = []
    missing = sorted(set(by_id) - set(cur))
    extra = sorted(set(cur) - set(by_id))
    if missing:
        errors.append(f"missing from ci_cases: {missing}")
    if extra:
        errors.append(f"extra in ci_cases: {extra}")
    for cid in sorted(set(by_id) & set(cur)):
        a, b = cur[cid], by_id[cid]
        for field in ("phase", "job", "test_file", "num_gpus", "test_args", "expect"):
            if a.get(field) != b.get(field):
                errors.append(f"{cid}: {field} {a.get(field)!r} != inventory {b.get(field)!r}")
        if sorted(a.get("jobs", [])) != sorted(b.get("jobs", [])):
            errors.append(f"{cid}: jobs {a.get('jobs')} != inventory {b.get('jobs')}")
        env = b.get("env", {})
        pairs = (
            ("SLIME_TEST_USE_DEEPEP", "use_deepep"),
            ("SLIME_TEST_USE_FP8_ROLLOUT", "use_fp8_rollout"),
            ("SLIME_TEST_ENABLE_EVAL", "enable_eval"),
        )
        if env:
            for env_key, field in pairs:
                if env.get(env_key) != a.get(field):
                    errors.append(f"{cid}: {field} {a.get(field)!r} != inventory env {env.get(env_key)!r}")
    if errors:
        print("inventory comparison FAILED:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print(f"inventory comparison OK: {len(items)} cases match {inventory}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workflow", type=Path, default=DEFAULT_WORKFLOW)
    ap.add_argument("--known-failures", type=Path, default=DEFAULT_KNOWN)
    ap.add_argument("--job", default="all", help="cpu, all, or a native GPU job name")
    ap.add_argument("--format", choices=["json", "matrix", "tsv"], default="json")
    ap.add_argument("--summary", action="store_true", help="print counts summary instead of cases")
    ap.add_argument("--compare-inventory", type=Path, default=None)
    ns = ap.parse_args()

    known = load_known_failures(ns.known_failures)
    items = parse_workflow_cases(ns.workflow, known)
    if ns.compare_inventory:
        return compare_inventory(items, ns.compare_inventory)
    if ns.summary:
        return summarize(items)
    cases = select_cases(items, ns.job)
    print(emit(cases, ns.format))
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Classify one slime test run for the PPU CI.

Exit codes:
  0 - passed, or failed with an accepted baseline outcome (known/border)
  1 - new failure, unexpected failure signature, or timeout
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

DEFAULT_KNOWN = Path(__file__).resolve().with_name("known_failures.txt")
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def strip_ansi(s: str) -> str:
    return ANSI.sub("", s)


def recent_text(log: str, max_lines: int = 600) -> str:
    lines = strip_ansi(log).splitlines()
    return "\n".join(lines[-max_lines:])


def parse_pytest_summary(log: str) -> tuple[bool, int, int]:
    passed = failed = 0
    found = False
    for line in log.splitlines()[-60:]:
        line = strip_ansi(line)
        if "passed" in line or "failed" in line or "error" in line:
            m = re.search(r"(\d+) passed", line)
            if m and " in " in line:
                found = True
                passed = int(m.group(1))
                mf = re.search(r"(\d+) (?:failed|error|errors)", line)
                failed = int(mf.group(1)) if mf else 0
    return found, passed, failed


def classify_failure(test_file: str, log: str) -> str:
    """Same rules as ppu-ut-20261215/scripts/run_ut.py."""
    tail = recent_text(log, 600)
    # Known-2: nixl transport segfault through Ray's object-release callback.
    if any(k in tail for k in ("free_actor_object_callback", "PyTraceBack_Here", "PyException_GetTraceback")):
        return "KNOWN-2"
    if "SYSTEM_ERROR" in tail and "nixl" in tail.lower():
        return "KNOWN-2"
    if re.search(r"Segmentation fault|SIGSEGV", tail):
        return "KNOWN-2"
    # Known-1: precision gate assertion (1e-8 tolerance / PPU FA known issue).
    if "AssertionError" in tail and re.search(r"train/(ppo_kl|kl_loss)", tail):
        return "KNOWN-1"
    if "AssertionError" in tail and "rollout/log_probs" in tail and "1e-8" in tail:
        return "KNOWN-1"
    if "train_metric_utils.py" in tail and "log_rollout_data" in tail:
        return "KNOWN-1"
    return "NEW"


def load_known_failures(path: Path) -> dict[str, str]:
    known: dict[str, str] = {}
    if not path.is_file():
        return known
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            parts = line.split()
        if len(parts) >= 2:
            known[parts[0]] = parts[1]
    return known


def emit_annotation(level: str, title: str, message: str) -> None:
    msg = message.replace("\n", " ").replace("%", "%25").replace("\r", "%0D")
    print(f"::{level} title={title}::{msg}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-file", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--rc", type=int, required=True)
    ap.add_argument("--expect", default=None, choices=["pass", "known1", "known2", "border"])
    ap.add_argument("--known-failures", type=Path, default=DEFAULT_KNOWN)
    ap.add_argument("--timeout", action="store_true", help="the test hit the runner timeout")
    ap.add_argument("--cpu", action="store_true", help="CPU/unit-test mode (rc only, no baseline)")
    ns = ap.parse_args()

    basename = Path(ns.test_file).name
    log_path = Path(ns.log)
    log = log_path.read_text(errors="replace") if log_path.is_file() else ""
    expect = ns.expect
    if expect is None:
        expect = load_known_failures(ns.known_failures).get(basename, "pass")

    found, passed, failed = parse_pytest_summary(log)
    pytest_info = f"pytest_found={int(found)} passed={passed} failed={failed}"
    signature = ""

    if ns.cpu:
        if ns.timeout:
            status = "TIMEOUT"
            code = 1
        elif ns.rc == 0 and not (found and failed > 0):
            status = "PASS"
            code = 0
        else:
            status = "FAIL-NEW"
            signature = classify_failure(basename, log)
            code = 1
        print(
            f"[classify] test={basename} mode=cpu expect={expect} rc={ns.rc} "
            f"status={status} signature={signature or '-'} {pytest_info}"
        )
        return code

    if ns.timeout:
        signature = classify_failure(basename, log)
        print(
            f"[classify] test={basename} mode=gpu expect={expect} rc={ns.rc} "
            f"status=TIMEOUT signature={signature} {pytest_info}"
        )
        emit_annotation(
            "error",
            "PPU test timeout",
            f"{basename} hit the runner timeout (expect={expect}); timeouts always fail",
        )
        return 1

    if ns.rc == 0:
        extra = " (known/border case passed: positive deviation)" if expect != "pass" else ""
        print(
            f"[classify] test={basename} mode=gpu expect={expect} rc={ns.rc} "
            f"status=PASS signature=- {pytest_info}{extra}"
        )
        return 0

    signature = classify_failure(basename, log)
    if expect == "border":
        status = "FAIL-KNOWN-BORDER"
        code = 0
    elif expect == "known1" and signature == "KNOWN-1":
        status = "FAIL-KNOWN-1"
        code = 0
    elif expect == "known2" and signature == "KNOWN-2":
        status = "FAIL-KNOWN-2"
        code = 0
    else:
        status = "FAIL-NEW"
        code = 1
        if expect in ("known1", "known2"):
            msg = (
                f"{basename} failed with unexpected signature {signature} "
                f"(expected {expect.upper().replace('KNOWN', 'KNOWN-')})"
            )
        else:
            msg = f"{basename} failed with signature {signature} (not in known_failures baseline)"
        emit_annotation("error", "PPU test failure", msg)

    print(
        f"[classify] test={basename} mode=gpu expect={expect} rc={ns.rc} "
        f"status={status} signature={signature} {pytest_info}"
    )
    if code == 0:
        emit_annotation(
            "notice",
            "PPU expected failure",
            f"{basename} failed as expected ({status}, signature={signature})",
        )
    return code


if __name__ == "__main__":
    sys.exit(main())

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
VALID_CATEGORIES = {"known1", "known2", "known3", "known4", "border"}
# Known-3: the PPU DeepGEMM wheel has no FP8 grouped GEMM for 810E; the device
# assert below is printed by the engine thousands of lines before the tail.
KNOWN3_AIU_ASSERT = "Support for AIU_LOAD has not been enabled for PPU0015_AIU_LOAD_IMPL"
# Known-4: the deterministic tests self-skip when the PPU wheels lack the
# deterministic inference stack; the test exits 0 with `skipped > 0`.
KNOWN4_SKIP_MARKERS = (
    "deterministic stack unavailable",
    "AssertionError: DeepGEMM lacks set_batch_invariant",
)
KNOWN1_METRIC_ASSERT = re.compile(r'assert\s+log_dict\["train/(?:kl_loss|ppo_kl)"\]\s*<\s*1e-8')
KNOWN1_OPD_ASSERT = re.compile(
    r'assert\s+abs\(reduced_log_dict\["rollout/log_probs"\]\s*-\s*'
    r'reduced_log_dict\["rollout/ref_log_probs"\]\)\s*<\s*1e-8'
)


def strip_ansi(s: str) -> str:
    return ANSI.sub("", s)


def normalize_test_key(test_file: str) -> str:
    key = test_file.replace("\\", "/").strip()
    while key.startswith("./"):
        key = key[2:]
    if key.startswith("tests/"):
        key = key[len("tests/") :]
    return key


def recent_text(log: str, max_lines: int = 600) -> str:
    lines = strip_ansi(log).splitlines()
    return "\n".join(lines[-max_lines:])


def parse_pytest_summary(log: str) -> tuple[bool, int, int, int]:
    passed = failed = skipped = 0
    found = False
    for line in log.splitlines()[-60:]:
        line = strip_ansi(line)
        if not ("passed" in line or "failed" in line or "error" in line or "skipped" in line):
            continue
        if " in " not in line:
            continue
        mp = re.search(r"(\d+) passed", line)
        mf = re.search(r"(\d+) (?:failed|error|errors)", line)
        ms = re.search(r"(\d+) skipped", line)
        if mp or mf or ms:
            found = True
            passed = int(mp.group(1)) if mp else 0
            failed = int(mf.group(1)) if mf else 0
            skipped = int(ms.group(1)) if ms else 0
    return found, passed, failed, skipped


def classify_failure(test_file: str, log: str) -> str:
    """Same rules as ppu-ut-20261215/scripts/run_ut.py, tightened to real signatures."""
    tail = recent_text(log, 600)
    # Known-3: 810E cannot run FP8 MoE experts through DeepGEMM (wheel limitation).
    if KNOWN3_AIU_ASSERT in strip_ansi(log):
        return "KNOWN-3"
    # Known-2: nixl transport segfault through Ray's object-release callback.
    if (
        "free_actor_object_callback" in tail
        and ("PyTraceBack_Here" in tail or "PyException_GetTraceback" in tail)
        and "SYSTEM_ERROR" in tail
    ):
        return "KNOWN-2"
    if "SYSTEM_ERROR" in tail and "nixl" in tail.lower():
        return "KNOWN-2"
    # Known-1: precision gate assertion (1e-8 tolerance / PPU FA known issue).
    if "AssertionError" in tail and (KNOWN1_METRIC_ASSERT.search(tail) or KNOWN1_OPD_ASSERT.search(tail)):
        return "KNOWN-1"
    return "NEW"


def is_known4_skip(log: str) -> bool:
    """The deterministic gate skipped because the PPU wheels lack the stack."""
    text = strip_ansi(log)
    return all(marker in text for marker in KNOWN4_SKIP_MARKERS)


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
        test_file, category = normalize_test_key(parts[0]), parts[1]
        if category not in VALID_CATEGORIES:
            raise SystemExit(f"{path}:{lineno}: unknown category {category!r}")
        if test_file in known and known[test_file] != category:
            raise SystemExit(
                f"{path}:{lineno}: conflicting categories for {test_file}: " f"{known[test_file]} vs {category}"
            )
        known[test_file] = category
    return known


def emit_annotation(level: str, title: str, message: str) -> None:
    msg = message.replace("\n", " ").replace("%", "%25").replace("\r", "%0D")
    print(f"::{level} title={title}::{msg}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-file", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--rc", type=int, required=True)
    ap.add_argument("--expect", default=None, choices=["pass", "known1", "known2", "known3", "known4", "border"])
    ap.add_argument("--known-failures", type=Path, default=DEFAULT_KNOWN)
    ap.add_argument("--timeout", action="store_true", help="the test hit the runner timeout")
    ap.add_argument("--cpu", action="store_true", help="CPU/unit-test mode (rc only, no baseline)")
    ns = ap.parse_args()

    basename = Path(ns.test_file).name
    test_key = normalize_test_key(ns.test_file)
    log_path = Path(ns.log)
    log = log_path.read_text(errors="replace") if log_path.is_file() else ""
    expect = ns.expect
    if expect is None:
        expect = load_known_failures(ns.known_failures).get(test_key, "pass")

    found, passed, failed, skipped = parse_pytest_summary(log)
    pytest_info = f"pytest_found={int(found)} passed={passed} failed={failed} skipped={skipped}"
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
        if found and skipped > 0:
            if expect == "known4" and is_known4_skip(log):
                print(
                    f"[classify] test={basename} mode=gpu expect={expect} rc={ns.rc} "
                    f"status=FAIL-KNOWN-4 signature=KNOWN-4 {pytest_info}"
                )
                emit_annotation(
                    "notice",
                    "PPU expected failure",
                    f"{basename} skipped as expected (FAIL-KNOWN-4, signature=KNOWN-4): "
                    "deterministic inference stack unavailable in the PPU wheels",
                )
                return 0
            print(
                f"[classify] test={basename} mode=gpu expect={expect} rc={ns.rc} "
                f"status=FAIL-SKIPPED signature=- {pytest_info}"
            )
            emit_annotation(
                "error",
                "PPU test skipped",
                f"{basename} exited 0 but pytest reported {skipped} skipped test(s); " "required test did not execute",
            )
            return 1
        if found and passed == 0:
            print(
                f"[classify] test={basename} mode=gpu expect={expect} rc={ns.rc} "
                f"status=FAIL-NO-TESTS signature=- {pytest_info}"
            )
            emit_annotation(
                "error",
                "PPU test did not run",
                f"{basename} exited 0 but pytest reported no passed tests",
            )
            return 1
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
    elif expect == "known3" and signature == "KNOWN-3":
        status = "FAIL-KNOWN-3"
        code = 0
    else:
        status = "FAIL-NEW"
        code = 1
        if expect in ("known1", "known2", "known3", "known4"):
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

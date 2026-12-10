"""Color-coded automated test runner printing green PASS and red FAIL diagnostics."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class ColorResult(unittest.TestResult):
    """Collect per-test PASS/FAIL/SKIP status with timing."""

    def __init__(self):
        super().__init__()
        self.records = []
        self._start = 0.0

    def startTest(self, test):
        super().startTest(test)
        self._start = time.perf_counter()

    def addSuccess(self, test):
        super().addSuccess(test)
        self.records.append(("PASS", test.id(), time.perf_counter() - self._start, ""))

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.records.append(("FAIL", test.id(), time.perf_counter() - self._start, self._exc_info_to_string(err, test)))

    def addError(self, test, err):
        super().addError(test, err)
        self.records.append(("FAIL", test.id(), time.perf_counter() - self._start, self._exc_info_to_string(err, test)))

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self.records.append(("SKIP", test.id(), time.perf_counter() - self._start, str(reason)))


def format_badge(status, use_color):
    if not use_color:
        return f"[{status:4s}]"
    if status == "PASS":
        return "\033[1;32m[PASS]\033[0m"
    if status == "FAIL":
        return "\033[1;31m[FAIL]\033[0m"
    return "\033[1;33m[SKIP]\033[0m"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run PhFF-ML verification suite with green PASS / red FAIL output.")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI color escape codes")
    parser.add_argument("--pattern", default="test_surrogate*.py", help="Test file discovery pattern inside tests/")
    args = parser.parse_args()

    use_color = not args.no_color
    t_all = time.perf_counter()

    header = "=" * 76
    print(header)
    print("PhFF-ML Automated Verification Suite")
    print(header)

    loader = unittest.TestLoader()
    suite = loader.discover(str(REPO_ROOT / "tests"), pattern=args.pattern)
    result = ColorResult()
    suite.run(result)

    # Also verify the production baseline recipe and parameter budget (251,619 params).
    t_rec = time.perf_counter()
    env = dict(os.environ)
    env.setdefault("MKL_THREADING_LAYER", "GNU")
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "benchmark" / "verify_baseline_recipe.py")],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    rec_dt = time.perf_counter() - t_rec
    if proc.returncode == 0:
        result.records.append(("PASS", "benchmark.verify_baseline_recipe.production_budget", rec_dt, ""))
    else:
        detail = (proc.stdout + "\n" + proc.stderr).strip()
        result.records.append(("FAIL", "benchmark.verify_baseline_recipe.production_budget", rec_dt, detail))

    n_pass = 0
    n_fail = 0
    n_skip = 0
    for status, test_id, elapsed, detail in result.records:
        badge = format_badge(status, use_color)
        short_name = test_id.split(".")[-1]
        print(f"  {badge} {short_name:<58s} ({elapsed:5.2f}s)")
        if status == "PASS":
            n_pass += 1
        elif status == "FAIL":
            n_fail += 1
            if detail:
                for line in detail.splitlines()[-8:]:
                    print(f"         {line}")
        else:
            n_skip += 1

    total_dt = time.perf_counter() - t_all
    print("-" * 76)
    overall = "PASS" if n_fail == 0 else "FAIL"
    overall_badge = format_badge(overall, use_color)
    print(
        f"Summary: {overall_badge}  {n_pass} passed, {n_fail} failed, {n_skip} skipped  "
        f"(total {total_dt:.2f}s)"
    )
    print(header)
    sys.exit(0 if n_fail == 0 else 1)

#!/usr/bin/env python3
"""Run isolated QA for the Sagan Trade synthetic LOB feature in Google Colab.

This script checks out the known merged commit, creates a separate virtual
environment, runs tests/quality gates, and writes /content/sagan-trade-qa-report.txt.
It does not modify the repository, commit, push, or deploy anything.
"""

from __future__ import annotations

import getpass
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPOSITORY = "That-Tech-Geek/sagan-trade"
TARGET_SHA = "9e6d92627d5eec287bfe386e2ad73487d2857f17"
WORK = Path("/content/sagan-trade-qa")
VENV = Path("/content/sagan-trade-qa-venv")
REPORT = Path("/content/sagan-trade-qa-report.txt")


def main() -> int:
    print("SAGAN TRADE — ISOLATED COLAB QA")
    print("Repository:", REPOSITORY)
    print("Target SHA:", TARGET_SHA)

    username = input("GitHub username (blank for public clone): ").strip()
    token = getpass.getpass("GitHub PAT (hidden; blank for public clone): ").strip()

    lines: list[str] = []
    results: list[tuple[str, str]] = []

    def log(message: str = "") -> None:
        print(message)
        lines.append(message)

    def save() -> None:
        REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def step(
        name: str,
        command: list[str],
        *,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        timeout: int = 900,
    ) -> str:
        log("\n" + "=" * 72)
        log(name)
        log("=" * 72)
        log("$ " + " ".join(command))
        started = time.time()
        try:
            result = subprocess.run(
                command,
                cwd=str(cwd) if cwd else None,
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                check=False,
            )
            log((result.stdout or "(no output)").rstrip())
            status = "PASS" if result.returncode == 0 else "FAIL"
            log(f"RESULT: {status} | exit={result.returncode} | {time.time()-started:.1f}s")
        except subprocess.TimeoutExpired as exc:
            output = exc.stdout or ""
            if isinstance(output, bytes):
                output = output.decode(errors="replace")
            log(str(output))
            status = "TIMEOUT"
            log(f"RESULT: TIMEOUT after {timeout}s")
        except Exception as exc:  # keep the remaining diagnostics running
            status = "ERROR"
            log(f"RESULT: ERROR | {type(exc).__name__}: {exc}")
        results.append((name, status))
        save()
        return status

    log("Started: " + datetime.now(timezone.utc).isoformat())
    log("Python: " + sys.version.replace("\n", " "))
    log("Platform: " + sys.platform)

    for path in (WORK, VENV):
        if path.exists():
            shutil.rmtree(path)

    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    askpass = Path("/tmp/sagan-qa-askpass.sh")
    if token:
        askpass.write_text(
            '#!/bin/sh\n'
            'case "$1" in\n'
            '  *Username*) printf "%s" "$SAGAN_GITHUB_USER" ;;\n'
            '  *Password*) printf "%s" "$SAGAN_GITHUB_TOKEN" ;;\n'
            '  *) printf "" ;;\n'
            'esac\n',
            encoding="utf-8",
        )
        askpass.chmod(0o700)
        env.update({
            "GIT_ASKPASS": str(askpass),
            "GIT_ASKPASS_REQUIRE": "force",
            "SAGAN_GITHUB_USER": username or "x-access-token",
            "SAGAN_GITHUB_TOKEN": token,
        })

    clone = step(
        "1. Clone repository",
        ["git", "clone", "--no-tags", "https://github.com/" + REPOSITORY + ".git", str(WORK)],
        env=env,
        timeout=300,
    )
    for key in ("GIT_ASKPASS", "GIT_ASKPASS_REQUIRE", "SAGAN_GITHUB_USER", "SAGAN_GITHUB_TOKEN"):
        env.pop(key, None)
    token = ""
    if askpass.exists():
        askpass.unlink()
    if clone != "PASS":
        log("Clone failed; stopping.")
        save()
        return 1

    if step("2. Checkout exact target commit",
            ["git", "checkout", "--detach", TARGET_SHA], cwd=WORK) != "PASS":
        return 1

    actual = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=WORK, text=True
    ).strip()
    log("Expected SHA: " + TARGET_SHA)
    log("Actual SHA:   " + actual)
    status = "PASS" if actual == TARGET_SHA else "FAIL"
    results.append(("Exact commit verification", status))
    save()
    if status != "PASS":
        raise RuntimeError("Checked-out commit does not match target SHA.")

    step("3. Git working tree status", ["git", "status", "--short"], cwd=WORK)

    if step("4. Create isolated virtual environment",
            [sys.executable, "-m", "venv", str(VENV)], timeout=180) != "PASS":
        return 1

    python = VENV / "bin" / "python"
    pip = [str(python), "-m", "pip"]

    step("5. Upgrade packaging tools",
         pip + ["install", "--upgrade", "pip", "setuptools", "wheel"], timeout=600)

    # ci + docs extras avoid the dev extra's ipykernel dependency.
    # build and twine are installed explicitly because they are not in ci/docs.
    install = step(
        "6. Install project CI/docs dependencies and packaging tools",
        pip + ["install", "-e", ".[ci,docs]", "build", "twine"],
        cwd=WORK,
        timeout=1800,
    )
    if install != "PASS":
        log("Dependency installation failed; later checks may fail too.")

    step("7. Dependency consistency in isolated venv", pip + ["check"], cwd=WORK, timeout=180)

    step(
        "8. Package import smoke test",
        [str(python), "-c",
         "import sagan_trade; print('sagan_trade:', sagan_trade.__version__)"],
        cwd=WORK,
        timeout=180,
    )

    step("9. Full pytest suite", [str(python), "-m", "pytest"], cwd=WORK, timeout=1800)
    step("10. Focused microstructure tests",
         [str(python), "-m", "pytest", "-q", "tests/test_microstructure.py"],
         cwd=WORK, timeout=600)

    step("11. Ruff lint", [str(python), "-m", "ruff", "check", "."], cwd=WORK, timeout=600)
    step("12. Ruff format check",
         [str(python), "-m", "ruff", "format", "--check", "."], cwd=WORK, timeout=600)
    step("13. Mypy",
         [str(python), "-m", "mypy", "sagan", "sagan_trade"], cwd=WORK, timeout=900)
    step("14. MkDocs strict build",
         [str(python), "-m", "mkdocs", "build", "--strict"], cwd=WORK, timeout=900)
    step("15. Build wheel and source distribution",
         [str(python), "-m", "build"], cwd=WORK, timeout=900)
    step("16. Validate distributions",
         [str(python), "-m", "twine", "check", "dist/*"], cwd=WORK, timeout=300)

    stress = WORK / "qa_lob_stress.py"
    stress.write_text('''
from sagan_trade.microstructure import EventType, SyntheticLOBConfig, SyntheticLOBGenerator

N = 100_000
config = SyntheticLOBConfig(seed=20261217)
generator = SyntheticLOBGenerator(config)
book = generator.create_book()
counts = {kind: 0 for kind in EventType}
market_trades = 0
filled_quantity = 0
max_open_orders = book.open_order_count

for i, event in enumerate(generator.generate_events(N), start=1):
    book.advance_time(event.timestamp_ns)
    counts[event.event_type] += 1
    if event.event_type is EventType.ADD_LIMIT:
        book.submit_limit(event.side, event.price, event.quantity, order_id=event.order_id)
    elif event.event_type is EventType.CANCEL:
        if event.order_id:
            book.cancel(event.order_id)
    else:
        report = book.submit_market(event.side, event.quantity, order_id=event.order_id)
        market_trades += len(report.trades)
        filled_quantity += report.filled_quantity
    max_open_orders = max(max_open_orders, book.open_order_count)
    if i % 1000 == 0:
        snap = book.snapshot(depth=config.depth_levels)
        assert snap.best_bid is None or snap.best_ask is None or snap.best_bid < snap.best_ask
        assert all(qty > 0 for _, qty in snap.bids + snap.asks)

snap = book.snapshot(depth=config.depth_levels)
assert sum(counts.values()) == N
assert snap.best_bid is None or snap.best_ask is None or snap.best_bid < snap.best_ask
print("Events:", N)
print("Event counts:", {k.value: v for k, v in counts.items()})
print("Market trade count:", market_trades)
print("Filled quantity:", filled_quantity)
print("Maximum open orders:", max_open_orders)
print("Final best bid/ask:", snap.best_bid, snap.best_ask)
print("100K synthetic replay: PASS")
'''.lstrip(), encoding="utf-8")

    step("17. 100,000-event synthetic LOB stress replay",
         [str(python), str(stress)], cwd=WORK, timeout=1200)

    final_sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=WORK, text=True
    ).strip()
    results.append(("Final commit verification", "PASS" if final_sha == TARGET_SHA else "FAIL"))

    log("\n" + "=" * 72)
    log("FINAL SUMMARY")
    log("=" * 72)
    log("Final SHA: " + final_sha)
    for name, result in results:
        log(f"{result:8} | {name}")
    passed = sum(result == "PASS" for _, result in results)
    failed = len(results) - passed
    log(f"\nTOTAL: {passed} PASS | {failed} FAIL/TIMEOUT/ERROR")
    log("No repository changes, commits, pushes, or deployments were made by this runner.")
    log("Finished: " + datetime.now(timezone.utc).isoformat())
    save()

    print("\nReport saved to:", REPORT)
    print("Download it from the Colab Files panel.")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

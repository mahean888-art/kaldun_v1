"""Drive the demo script end-to-end in a real browser and capture it.

The exact flow from the build spec: open the board (today's questions, already
answered) -> top card: probability, timeline with measured Δp per event,
evidence trail -> type "assume the ceasefire fails" -> watch the cards move
together with deltas -> open the calibration plot.

Usage: python scripts/demo_walkthrough.py [outdir]
Requires the API on :8000 and the UI on :3000.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

UI = "http://localhost:3000"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "demo_captures")
OUT.mkdir(parents=True, exist_ok=True)

# sandbox images pre-install Chromium at a fixed path; honor it when the pip
# package pins a different build
_CHROMIUM = os.environ.get("KALDUN_CHROMIUM", "/opt/pw-browsers/chromium-1194/chrome-linux/chrome")


def shot(page, name: str, full: bool = False) -> None:
    page.screenshot(path=str(OUT / f"{name}.png"), full_page=full)
    print(f"  captured {name}.png")


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=_CHROMIUM if Path(_CHROMIUM).exists() else None
        )
        ctx = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=2)
        page = ctx.new_page()

        print("1. the board — every card decoded from one state")
        page.goto(UI, wait_until="networkidle")
        page.wait_for_selector(".qcard", timeout=120_000)
        time.sleep(1.0)
        shot(page, "01_board")
        shot(page, "01b_board_full", full=True)

        print("2. top card — probability, band, fan chart, causal timeline")
        page.goto(f"{UI}/q/gas-3p70-by-july-31", wait_until="networkidle")
        page.wait_for_selector(".tl-node", timeout=300_000)  # first load computes occlusion
        time.sleep(1.0)
        shot(page, "02_question_gas")
        shot(page, "02b_question_gas_full", full=True)

        print("3. the edit — 'assume the ceasefire fails'")
        page.goto(UI, wait_until="networkidle")
        page.wait_for_selector(".chatbox input")
        page.fill(".chatbox input", "assume the ceasefire fails")
        shot(page, "03_typing_edit")
        page.press(".chatbox input", "Enter")
        page.wait_for_url("**/scenario/**", timeout=300_000)
        page.wait_for_selector(".cmp-row", timeout=300_000)
        try:  # wait for the fan overlay from the 'done' event
            page.wait_for_selector("svg text:has-text('edited')", timeout=180_000)
        except Exception:
            pass
        time.sleep(1.0)
        shot(page, "04_scenario_ceasefire_fails")
        shot(page, "04b_scenario_full", full=True)

        print("4. calibration — every number gets graded")
        page.goto(f"{UI}/calibration", wait_until="networkidle")
        page.wait_for_selector("table.data", timeout=60_000)
        time.sleep(0.8)
        shot(page, "05_calibration")

        print("5. the ledger — receipts")
        page.goto(f"{UI}/ledger", wait_until="networkidle")
        page.wait_for_selector("table.data td", timeout=60_000)
        shot(page, "06_ledger")

        browser.close()
        print(f"\nall captures in {OUT.resolve()}")


if __name__ == "__main__":
    main()

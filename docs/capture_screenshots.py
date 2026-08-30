#!/usr/bin/env python
"""
Capture the dashboard screenshots used in the README.

    pip install playwright && python -m playwright install chromium
    # with the API on :8000 and the dashboard on :3000
    python docs/capture_screenshots.py

Notes worth keeping:
  - `wait_until="networkidle"` never fires: the dashboard polls /audit-log
    every 2.5s, so the network is never idle. We wait on a selector instead.
  - The result panel and the trace drawer are captured as ELEMENT screenshots.
    Once the result appears the right column is taller than the left, so a
    viewport shot would be half empty.
  - Clicks fired before React hydrates are silently dropped: the markup is
    server-rendered, so the button exists but has no handler yet. We click and
    then VERIFY the expected state change, retrying if it did not happen.
"""
from __future__ import annotations

import asyncio
import os

from playwright.async_api import async_playwright

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "screenshots")
URL = os.environ.get("FRM_DASHBOARD_URL", "http://127.0.0.1:3000")
DESKTOP = {"width": 1512, "height": 950}
MOBILE = {"width": 390, "height": 844}


async def click_until(page, selector: str, confirm: str, tries: int = 6) -> None:
    """
    Click `selector` until `confirm` appears.

    A server-rendered button is present in the DOM before React attaches its
    handler, so an early click does nothing at all — no request, no error, no
    visible change. Waiting on a fixed timeout is unreliable; confirming the
    resulting state change is not.
    """
    for attempt in range(tries):
        await page.locator(selector).first.click()
        try:
            await page.wait_for_selector(confirm, timeout=5000)
            return
        except Exception:
            await page.wait_for_timeout(1000)
    raise RuntimeError(f"{selector!r} never produced {confirm!r} after {tries} attempts")


async def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page(viewport=DESKTOP, device_scale_factor=2)

        await page.goto(URL, wait_until="domcontentloaded")
        await page.wait_for_selector(".tbl tbody tr", timeout=60000)
        await page.wait_for_timeout(3000)
        await page.screenshot(path=f"{OUT}/01-overview.png")
        print("01-overview")

        # Score a REAL high-risk held-out transaction, with all its features.
        # The caption only says "held-out" once the full row is actually loaded,
        # so it is a reliable confirmation that the click registered.
        await click_until(page, "button:has-text('Load risky example')",
                          "text=Scoring a real held-out")
        await page.wait_for_timeout(1200)
        await click_until(page, "button:has-text('Run risk analysis')", ".result")
        await page.wait_for_timeout(2500)
        decision = (await page.inner_text(".result-head .badge")).strip()
        print(f"   scored -> {decision}")

        await page.locator(".result").scroll_into_view_if_needed()
        await page.wait_for_timeout(1200)
        await page.locator(".result").screenshot(path=f"{OUT}/02-risk-analysis.png")
        print("02-risk-analysis")

        await click_until(page, "button:has-text('Decision trace')", ".drawer")
        await page.wait_for_timeout(2000)
        await page.locator(".drawer").screenshot(path=f"{OUT}/03-decision-trace.png")
        print("03-decision-trace")
        await page.keyboard.press("Escape")
        await page.wait_for_timeout(1000)

        for label, name in [("Rules", "04-rules"),
                            ("Models", "05-models"),
                            ("Audit Logs", "06-audit-logs")]:
            await page.click(f".nav-link:has-text('{label}')")
            await page.wait_for_timeout(4000)
            await page.evaluate("window.scrollTo(0, 0)")
            await page.wait_for_timeout(1200)
            await page.screenshot(path=f"{OUT}/{name}.png")
            print(name)

        await page.set_viewport_size(MOBILE)
        await page.click(".nav-link:has-text('Overview')")
        await page.wait_for_timeout(3500)
        await page.evaluate("window.scrollTo(0, 0)")
        await page.wait_for_timeout(1200)
        await page.screenshot(path=f"{OUT}/07-mobile.png")
        print("07-mobile")

        await browser.close()
    print(f"\nwrote 7 screenshots to {OUT}")


if __name__ == "__main__":
    asyncio.run(main())

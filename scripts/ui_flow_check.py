"""End-to-end UI check with screenshots, driven through the installed Microsoft Edge.

    .venv\\Scripts\\python scripts\\ui_flow_check.py reports\\ui_inbox\\inbox [url]

Flow: New (one complaint) -> Import (10 dataset rows) -> fill any field Laya left to staff ->
Confirm routing -> the draft arrives in Review -> Hand off -> timeline.
The app must be running (default http://127.0.0.1:8502, the ChatGPT version) with Laya and the draft model reachable.
"""
import re
import sys
import time

from playwright.sync_api import sync_playwright

prefix = sys.argv[1] if len(sys.argv) > 1 else "ui"
url = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8502"
COMPLAINT = "Yesterday I found a $52 charge on my card that I did not make."


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


with sync_playwright() as p:
    try:
        b = p.chromium.launch(channel="msedge")
    except Exception:  # noqa: BLE001
        b = p.chromium.launch()
    page = b.new_page(viewport={"width": 1440, "height": 950}, device_scale_factor=2)
    shot = lambda n: page.screenshot(path=f"{prefix}_{n}.png")  # noqa: E731
    ok = True
    try:
        page.goto(url)
        page.get_by_role("button", name="New").wait_for(timeout=30000)
        page.wait_for_timeout(1500)
        shot("1_start")

        page.get_by_role("button", name="New").click()
        page.get_by_role("textbox").first.fill(COMPLAINT)
        page.get_by_role("textbox").first.press("Control+Enter")
        page.wait_for_timeout(800)
        page.get_by_role("button", name="Add").click()
        page.get_by_role("button", name="Confirm routing").wait_for(timeout=120000)
        page.keyboard.press("Escape")
        page.wait_for_timeout(1000)
        log("added")

        page.get_by_role("button", name="Import").first.click()
        page.wait_for_timeout(800)
        page.get_by_role("button", name="Import").last.click()
        page.wait_for_function("() => !document.querySelector('[data-testid=\"stProgress\"]')", timeout=600000)
        page.wait_for_timeout(1500)
        page.keyboard.press("Escape")
        page.wait_for_timeout(1000)
        log("imported")
        shot("2_inbox")

        if page.locator(".st-key-need_routing_destination").count():
            page.locator(".st-key-need_routing_destination").get_by_role("combobox").click()
            page.get_by_role("option").first.click()
            page.wait_for_timeout(1200)
        for key, value in ((".st-key-need_urgency_level", "High"), (".st-key-need_escalation_required", "No")):
            if page.locator(key).count():
                page.locator(key).get_by_role("radio", name=value).click()
                page.wait_for_timeout(1200)
        shot("3_routing")
        page.get_by_role("button", name="Confirm routing").click()
        page.wait_for_timeout(2500)
        log("routed")
        shot("4_next_case")

        review = page.locator(".st-key-inbox button").filter(has_not_text=re.compile("^$"))
        # The routed case is the only one in Review; wait for its draft, then open it.
        deadline = time.time() + 600
        while time.time() < deadline:
            for i in range(review.count()):
                review.nth(i).click()
                page.wait_for_timeout(700)
                if page.get_by_role("button", name="Hand off").count():
                    break
            if page.get_by_role("button", name="Hand off").count():
                break
            page.wait_for_timeout(5000)
        page.get_by_role("button", name="Hand off").wait_for(timeout=1000)
        log("draft ready")
        shot("5_review")

        page.get_by_role("button", name="Hand off").click()
        page.wait_for_timeout(2000)
        page.locator(".st-key-inbox button").last.click()
        page.get_by_text("Handed off", exact=True).last.wait_for(timeout=30000)
        page.wait_for_timeout(1000)
        log("handed off")
        shot("6_handed_off")
        log("OK")
    except Exception as e:  # noqa: BLE001
        ok = False
        log("FAIL", str(e).splitlines()[0])
        shot("error")
    finally:
        b.close()
    sys.exit(0 if ok else 1)

"""End-to-end UI check with screenshots, driven through the installed Microsoft Edge.

    .venv\\Scripts\\python scripts\\ui_flow_check.py reports\\ui_after\\after

Flow: generate -> reassign team -> stale draft -> regenerate -> confirm -> history.
The app must be running on http://127.0.0.1:8501 with Laya and the draft model reachable.
"""
import re
import sys
import time

from playwright.sync_api import sync_playwright

prefix = sys.argv[1] if len(sys.argv) > 1 else "ui"
COMPLAINT = "Yesterday I found a $52 charge on my card that I did not make."


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def pick(page, combo, option_text=None, last=False):
    combo.click()
    opts = page.get_by_role("option")
    opts.first.wait_for(timeout=10000)
    (opts.last if last else page.get_by_role("option", name=option_text, exact=True)).click()
    page.wait_for_timeout(800)


with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge")
    page = b.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=2)
    shot = lambda n: page.screenshot(path=f"{prefix}_{n}.png", full_page=True)  # noqa: E731
    ok = True
    try:
        page.goto("http://127.0.0.1:8501")
        box = page.get_by_role("textbox").first
        box.wait_for(timeout=30000)
        page.wait_for_timeout(1500)
        shot("1_empty")

        box.fill(COMPLAINT)
        box.press("Control+Enter")
        page.wait_for_timeout(800)
        page.get_by_role("button", name=re.compile("generate", re.I)).click()
        page.get_by_role("button", name=re.compile("regenerate|retry", re.I)).wait_for(timeout=240000)
        page.wait_for_timeout(1500)
        log("generated")
        shot("2_generated")

        combos = page.get_by_role("combobox")
        n = combos.count()
        # decision selects are the last three comboboxes on the workbench tab
        team, urg, esc = combos.nth(n - 3), combos.nth(n - 2), combos.nth(n - 1)
        pick(page, team, "Card Fraud & Security")
        for c in (urg, esc):
            pick(page, c, last=True)
        page.wait_for_timeout(1500)
        stale = page.get_by_text(re.compile("out of date|outdated|stale", re.I)).count()
        log("stale indicator", stale)
        shot("3_reassigned")
        if not stale:
            raise RuntimeError("no stale-draft indicator after reassigning")

        page.get_by_role("button", name=re.compile("regenerate", re.I)).click()
        page.get_by_text(re.compile("out of date|outdated|stale", re.I)).first.wait_for(state="detached", timeout=240000)
        page.wait_for_timeout(2000)  # let the rerun settle before clicking
        confirm = page.get_by_role("button", name=re.compile("confirm", re.I))
        confirm.wait_for(timeout=240000)
        page.wait_for_function(
            "() => [...document.querySelectorAll('button')].some(b => /confirm/i.test(b.innerText) && !b.disabled)",
            timeout=240000)
        confirm.click()
        page.get_by_text(re.compile("confirmed|saved", re.I)).first.wait_for(timeout=30000)
        log("confirmed")
        shot("4_confirmed")

        page.get_by_role("tab", name=re.compile("history", re.I)).click()
        page.wait_for_timeout(2500)
        shot("5_history")
        log("OK")
    except Exception as e:  # noqa: BLE001
        ok = False
        log("FAIL", str(e).splitlines()[0])
        shot("error")
    finally:
        b.close()
    sys.exit(0 if ok else 1)

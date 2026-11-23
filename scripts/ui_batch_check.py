"""UI check for the Batch tab: import N dataset rows, open one, draft, confirm. Saves screenshots.

    .venv\\Scripts\\python scripts\\ui_batch_check.py reports\\ui_batch\\batch [rows]
"""
import re
import sys
import time

from playwright.sync_api import sync_playwright

prefix = sys.argv[1] if len(sys.argv) > 1 else "batch"
rows = sys.argv[2] if len(sys.argv) > 2 else "10"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge")
    page = b.new_page(viewport={"width": 1440, "height": 1100}, device_scale_factor=2)
    shot = lambda n: page.screenshot(path=f"{prefix}_{n}.png", full_page=True)  # noqa: E731
    ok = True
    try:
        page.goto("http://127.0.0.1:8501")
        page.get_by_role("tab", name="Batch").click()
        page.wait_for_timeout(1500)
        count = page.get_by_label("Rows")
        count.fill(rows)
        count.press("Enter")
        page.wait_for_timeout(800)
        page.get_by_role("button", name="Import").click()
        page.get_by_text(re.compile(r"team matches dataset label")).wait_for(timeout=300000)
        page.wait_for_timeout(1500)
        log("imported")
        shot("1_queue")

        # select the first row of the queue grid (glide data grid: click the row-marker area)
        grid = page.locator('[data-testid="stDataFrame"]').first
        box = grid.bounding_box()
        page.mouse.click(box["x"] + 12, box["y"] + 35 + 17)
        page.get_by_role("button", name=re.compile("^Draft$")).wait_for(timeout=30000)
        log("opened case")
        page.get_by_role("button", name=re.compile("^Draft$")).click()
        page.get_by_role("textbox", name="Customer report").wait_for(timeout=240000)
        page.wait_for_timeout(1500)
        shot("2_case")
        combos = page.get_by_role("combobox")
        for i in range(combos.count()):
            c = combos.nth(i)
            if c.input_value() == "" and c.is_enabled():
                c.click()
                page.get_by_role("option").last.click()
                page.wait_for_timeout(800)
        if page.get_by_text(re.compile("out of date", re.I)).count():
            page.get_by_role("button", name=re.compile("Regenerate")).click()
            page.get_by_text(re.compile("out of date", re.I)).first.wait_for(state="detached", timeout=240000)
            page.wait_for_timeout(2000)
        page.wait_for_function(
            "() => [...document.querySelectorAll('button')].some(b => /^confirm$/i.test(b.innerText.trim()) && !b.disabled)",
            timeout=240000)
        page.get_by_role("button", name=re.compile("^Confirm$")).click()
        page.get_by_text("Saved", exact=True).first.wait_for(timeout=30000)
        page.wait_for_timeout(1500)
        log("confirmed")
        shot("3_saved")
        log("OK")
    except Exception as e:  # noqa: BLE001
        ok = False
        log("FAIL", str(e).splitlines()[0])
        shot("error")
    finally:
        b.close()
    sys.exit(0 if ok else 1)

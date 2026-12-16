"""Check the memory control, verified local file and repeat visits in Chrome."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.parse import urljoin

from playwright.sync_api import sync_playwright


def test(url, fetch, screenshot):
    with sync_playwright() as pw, TemporaryDirectory() as folder:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page()
        errors, ranges = [], []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("request", lambda r: ranges.append(r.url) if r.url.startswith("https://huggingface.co/") else None)
        page.goto(url)
        page.wait_for_selector("#run:enabled")
        page.wait_for_selector("#results tr")
        for width in (320, 390, 1280):
            page.set_viewport_size({"width": width, "height": 950})
            for study in ("routed", "depth"):
                page.select_option("#panel", study)
                assert page.locator("#results tr").count() == 8
                assert page.locator("#cases tr").count() == (24 if study == "routed" else 30)
                assert page.evaluate("document.documentElement.scrollWidth") <= width, width
            print("Layout", width)
        for mb in range(3, 25):
            page.locator("#budget").fill(str(mb))
            assert page.locator("#blocks span").count() == 32
        assert not ranges

        def execute(budget, calls, invalid=False):
            page.locator("#budget").fill(str(budget))
            page.select_option("#calls", str(calls))
            page.click("#run")
            page.wait_for_selector("#run:enabled", timeout=120000)
            status = page.inner_text("#status")
            if invalid:
                assert "damaged" in status, status
                return
            assert status.startswith("Verified"), status
            print(budget, calls, *(page.inner_text("#"+k) for k in ("method", "memory", "first", "total", "reads")))
            assert float(page.inner_text("#memory").split()[0]) <= budget
            assert page.evaluate("document.documentElement.scrollWidth") <= page.viewport_size["width"]

        if fetch:
            execute(3, 3)
            assert len(ranges) == 4
            page.reload()
            page.wait_for_selector("#forget:visible")
            for b in (8, 16, 21, 24, 3):
                execute(b, 3)
            execute(24, 1)
            assert "One slot at 3 MiB" in page.inner_text("#method")
            page.check("#learn")
            execute(24, 3)
            execute(3, 3)
            assert "Calibration averages" in page.inner_text("#receipt")
            execute(3, 1)
            assert len(ranges) == 4 and "Calibration averages" in page.inner_text("#receipt")
            page.set_viewport_size({"width": 320, "height": 820})
            execute(3, 3)
            page.set_viewport_size({"width": 1280, "height": 960})
        if screenshot:
            page.evaluate("window.scrollTo(0,0)")
            page.screenshot(path=screenshot, full_page=True)
        if fetch:
            page.click("#forget")
            page.wait_for_selector("#forget", state="hidden")
            page.reload()
            page.wait_for_selector("#import:visible")
            assert not page.is_visible("#forget")
            # Import a file produced by the original web app in a fresh origin profile.
            page.goto(urljoin(url, "compact.html"))
            page.click("#run")
            page.wait_for_selector("#save:visible", timeout=120000)
            path = Path(folder)/"expert.pmx"
            with page.expect_download() as d:
                page.click("#save")
            d.value.save_as(path)
            before = len(ranges)
            page.goto(url)
            page.wait_for_selector("#run:enabled")
            page.set_input_files("#file", path)
            execute(3, 3)
            page.click("#forget")
            page.wait_for_selector("#forget", state="hidden")
            with path.open("r+b") as f:
                f.seek(-1, 2)
                last = f.read(1)[0]
                f.seek(-1, 2)
                f.write(bytes([last ^ 1]))
            page.set_input_files("#file", path)
            execute(3, 3, True)
            assert len(ranges) == before and not page.is_visible("#forget")
            print("Reopen, removal, import and damaged archive checks passed")
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--url")
    p.add_argument("--screenshot")
    args = p.parse_args()
    if args.url:
        test(args.url, args.fetch, args.screenshot)
    else:
        with ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory="docs")) as s:
            Thread(target=s.serve_forever, daemon=True).start()
            try:
                test(f"http://127.0.0.1:{s.server_port}/window.html", args.fetch, args.screenshot)
            finally:
                s.shutdown()

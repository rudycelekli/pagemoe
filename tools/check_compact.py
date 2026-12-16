"""Exercise the dashboard. --fetch also saves and reopens a real Ergo projection."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from playwright.sync_api import sync_playwright


def test(url, fetch, screenshot):
    with sync_playwright() as pw, TemporaryDirectory() as folder:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page()
        errors, ranges = [], []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("request", lambda r: ranges.append(r.url) if r.url.startswith("https://huggingface.co/") else None)
        page.goto(url)
        page.wait_for_selector("#timing tr")
        page.wait_for_selector("#removed:not(:empty)")
        assert page.inner_text("#removed").replace(",", "") == "1448"
        assert page.locator("#plot div").count() == 16 and page.locator("#depthRows tr").count() == 32
        for width in (320, 390, 1280):
            page.set_viewport_size({"width": width, "height": 900})
            for phase, count in (("", 4), ("paired-", 5)):
                page.select_option("#phase", phase)
                for case in ["sky", "violin", "queue"]:
                    page.select_option("#group", case)
                    assert page.locator("#timing tr").count() == count
                    assert page.evaluate("document.documentElement.scrollWidth") <= width
            for panel in ("depth", "paired-depth", "paired-fresh"):
                page.select_option("#panel", panel)
                assert page.locator("#controls tr").count() == (4 if panel == "depth" else 5)
                assert page.locator("#depthRows tr").count() == 32
                assert page.evaluate("document.documentElement.scrollWidth") <= width
            print("Layout", width)
        assert not ranges

        def execute(valid=True):
            page.click("#run")
            page.wait_for_selector("#run:enabled", timeout=120000)
            status = page.inner_text("#status")
            print(status, page.inner_text("#live"))
            assert status.startswith("Verified") if valid else "does not match" in status

        if fetch:
            execute()
            assert len(ranges) == 4 and "20.82 MB" in page.inner_text("#live")
            page.select_option("#uses", "1")
            first = page.inner_text("#advice")
            page.select_option("#uses", "32")
            assert first and first != page.inner_text("#advice")
            path = Path(folder)/"saved.pmx"
            with page.expect_download() as download:
                page.click("#save")
            download.value.save_as(path)
            assert path.stat().st_size == 20822093
        if screenshot:
            page.evaluate("window.scrollTo(0,0)")
            page.screenshot(path=screenshot, full_page=True)
        if fetch:
            page.reload()
            page.click("summary:first-of-type")
            page.set_input_files("#file", path)
            for seed in ("83", "117", "221"):
                page.select_option("#seed", seed)
                execute()
                assert not page.is_visible("#estimate") and not page.is_visible("#save") and "Compact only" in page.inner_text("#elapsed")
            with path.open("r+b") as f:
                v = f.read(1)[0]
                f.seek(0)
                f.write(bytes([v ^ 1]))
            page.click("#clear")
            page.set_input_files("#file", path)
            execute(False)
            assert len(ranges) == 4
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
                test(f"http://127.0.0.1:{s.server_port}/compact.html", args.fetch, args.screenshot)
            finally:
                s.shutdown()

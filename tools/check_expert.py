"""Verify the public-page controls. --fetch runs the opt-in 36.8 MB live test."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from playwright.sync_api import sync_playwright


def test(url, fetch, screenshot):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page()
        errors, ranges = [], []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("request", lambda r: ranges.append(r.url) if r.url.startswith("https://huggingface.co/") else None)
        page.goto(url)
        page.wait_for_selector("#trade tr")
        assert not ranges
        for width in (320, 390, 1280):
            page.set_viewport_size({"width": width, "height": 900})
            for case in ["spanish", "story", "math"]:
                page.select_option("#prompt", case)
                assert page.locator("#trade tr").count() == 5
                for study in ("selective", "bank"):
                    page.select_option("#study", study)
                    assert page.locator("#reads tr").count() == 3
                    assert page.evaluate("document.documentElement.scrollWidth") <= width
            print("Layout", width)
        if fetch:
            page.click("#run")
            page.wait_for_selector("#run:enabled", timeout=120000)
            print(page.inner_text("#status"), page.inner_text("#live"))
            assert page.inner_text("#status").startswith("Verified")
            assert len(ranges) == 20 and "35.65 MB" in page.inner_text("#live")
        if screenshot:
            page.evaluate("window.scrollTo(0,0)")
            page.screenshot(path=screenshot, full_page=True)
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
                test(f"http://127.0.0.1:{s.server_port}/expert.html", args.fetch, args.screenshot)
            finally:
                s.shutdown()

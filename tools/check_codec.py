"""Local Chrome test. A temporary .pmq is removed with the browser context."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from playwright.sync_api import sync_playwright


def check(url, cache, key):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        p = browser.new_page()
        errors = []
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.goto(url)
        p.wait_for_selector("#scores tr")
        for width in (320, 390, 1200):
            p.set_viewport_size({"width": width, "height": 900})
            for i in range(8):
                p.select_option("#format", index=i)
                assert p.locator("#scores tr.active").count() == 1
                assert p.evaluate("document.documentElement.scrollWidth") <= width
        p.select_option("#format", key)
        p.select_option("#count", "8")
        p.fill("#prompt", "The capital of France is")
        p.set_input_files("#files", [cache/"model.safetensors", cache/"tokenizer.json"])

        def run():
            p.click("#run")
            p.wait_for_selector("#run:enabled", timeout=120000)
            status = p.inner_text("#status")
            print(status, p.inner_text("#speed"), p.inner_text("#reply"), flush=True)
            return status

        assert run().startswith("Done")
        reply = p.inner_text("#reply")
        assert reply and "0 cached" in p.inner_text("#speed")
        assert run().startswith("Done") and p.inner_text("#reply") == reply
        assert "22 cached" in p.inner_text("#speed")
        with p.expect_download() as d:
            p.click("#save")
        archive = d.value.path()
        assert archive.stat().st_size == 71512704+3522656+8
        p.reload()
        p.wait_for_selector("#scores tr")
        p.select_option("#count", "8")
        p.fill("#prompt", "The capital of France is")
        p.select_option("#format", key)
        p.set_input_files("#files", archive)
        assert run().startswith("Done") and p.inner_text("#reply") == reply
        with archive.open("r+b") as f:
            f.seek(-1, 2)
            last = f.read(1)[0]
            f.seek(-1, 2)
            f.write(bytes([last ^ 1]))
        p.reload()
        p.wait_for_selector("#scores tr")
        p.select_option("#format", key)
        p.set_input_files("#files", archive)
        assert "failed verification" in run()
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path(".cache/smol"))
    parser.add_argument("--url")
    parser.add_argument("--key", choices=["4-0", "4-1", "4-2"], default="4-1")
    args = parser.parse_args()
    if args.url:
        check(args.url, args.cache, args.key)
    else:
        handler = partial(SimpleHTTPRequestHandler, directory="docs")
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            Thread(target=server.serve_forever, daemon=True).start()
            try:
                check(f"http://127.0.0.1:{server.server_port}/codec.html", args.cache, args.key)
            finally:
                server.shutdown()

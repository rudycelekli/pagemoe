"""Check the public shared expert demo in an isolated Chrome profile."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from playwright.sync_api import sync_playwright


def check(url, count, screenshot, study, eager):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page()
        errors, requests = [], []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("request", lambda r: requests.append(r.url) if r.url.startswith("https://huggingface.co/") else None)
        page.goto(url)
        page.wait_for_selector("#run:enabled")
        if study:
            page.wait_for_selector("#table tr")
        for width in (320, 390, 1280):
            page.set_viewport_size({"width": width, "height": 950})
            for mb in (16, 8, 3):
                page.select_option("#limit", f"{mb} MiB")
                assert page.locator("#slots span").count() == (mb-1)*2
                assert page.evaluate("document.documentElement.scrollWidth") <= width, width
            if study:
                for name, size in [("train", 17), ("merge", 15), ("seed", 24), ("repeat", 23)]:
                    page.select_option("#choice", name)
                    assert page.locator("#table tr").count() == (5 if size<=17 else 6)
                    page.locator("#tiles button").last.click()
                    assert page.locator("#route span").count() == (size % 4 or 4)*8
                    page.locator("#tiles button").first.click()
                    assert page.evaluate("document.documentElement.scrollWidth") <= width, width
            print("Layout", width)
        assert not requests
        if count:
            page.select_option("#count", str(count))
            if not eager:
                page.select_option("#schedule", "group")
            page.click("#run")
            page.wait_for_selector("#run:enabled", timeout=300000)
            print(page.inner_text("#status"), page.inner_text("#live"), page.inner_text("#memory"), flush=True)
            assert page.inner_text("#status").startswith("Verified all") and "cleanup failed" not in page.inner_text("#status")
            assert float(page.inner_text("#memory").split()[0]) <= 3 and len(requests) == 5*count
            assert await_cleanup(page)
            expected = ("40 / 128" if count == 8 else "11 / 32") if eager else ("32 / 128" if count == 8 else "12 / 32")
            assert page.inner_text("#scans") == expected
            for width in (320, 1280):
                page.set_viewport_size({"width": width, "height": 950})
                assert page.evaluate("document.documentElement.scrollWidth") <= width
        if screenshot:
            page.evaluate("window.scrollTo(0,0)")
            page.screenshot(path=screenshot, full_page=True)
        assert not errors, errors
        browser.close()


def await_cleanup(page):
    return page.evaluate("""async()=>{
      const root=await navigator.storage.getDirectory();
      for await(const name of root.keys())if(name.startsWith('pagemoe-bank-'))return false;
      return true;
    }""")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--download", type=int, choices=[3, 8])
    p.add_argument("--url")
    p.add_argument("--eager", action="store_true")
    p.add_argument("--screenshot")
    p.add_argument("--demo-only", action="store_true")
    args = p.parse_args()
    if args.url:
        check(args.url, args.download, args.screenshot, not args.demo_only, args.eager)
    else:
        with ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory="docs")) as s:
            Thread(target=s.serve_forever, daemon=True).start()
            try:
                check(f"http://127.0.0.1:{s.server_port}/fleet.html", args.download,
                      args.screenshot, not args.demo_only, args.eager)
            finally:
                s.shutdown()

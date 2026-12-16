"""Open the public or local page. The self-test uses only synthetic data."""
import argparse
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from playwright.sync_api import sync_playwright


def check(page, url, screenshot, bank):
    errors = []
    page.on('pageerror', lambda exc: errors.append(str(exc)))
    page.goto(url)
    for width in (320, 390, 1280):
        page.set_viewport_size(dict(width=width, height=940))
        page.locator('#real').click()
        assert page.locator('#run').is_disabled()
        page.locator('#demo').click()
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
    page.locator('#run').click()
    page.locator('#stop').click()
    assert page.locator('#phase').text_content() == 'Stopped'
    if bank:
        page.locator('#real').click()
        page.locator('#local').set_input_files(bank)
    page.locator('#run').click()
    page.wait_for_function("document.getElementById('stop').hidden", timeout=150000)
    print(page.locator('#result').inner_text(), page.locator('#status').inner_text())
    assert page.locator('#phase').text_content() == 'All three matched'
    assert not errors, errors
    if bank:
        assert 'Local bank' in page.locator('#status').inner_text()
        assert 'published' in page.locator('#result').inner_text()
    if screenshot:
        page.screenshot(path=screenshot, full_page=True)
    if page.locator('.row').count():
        for case in ['repeat', 'seed', 'train', 'python']:
            for host in ['node', 'chrome']:
                page.select_option('#prompt', case)
                page.select_option('#host', host)
                assert page.locator('.row').count() == (6 if case in ['repeat', 'seed'] else 4) and page.locator('#routes span').count() == 80
                print(case, host, page.locator('#finding').inner_text())
    elif 'github.io' in url:
        raise ValueError('Missing results')


if __name__ == '__main__':
    from http.server import SimpleHTTPRequestHandler
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url')
    parser.add_argument('--bank', type=Path)
    parser.add_argument('--screenshot', type=Path)
    args = parser.parse_args()
    with ThreadingHTTPServer(('127.0.0.1', 0), partial(SimpleHTTPRequestHandler, directory='docs')) as srv:
        Thread(target=srv.serve_forever, daemon=True).start()
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel='chrome', headless=True)
            check(browser.new_page(), args.url or f'http://127.0.0.1:{srv.server_port}/chain.html', args.screenshot, args.bank)
            browser.close()
        srv.shutdown()

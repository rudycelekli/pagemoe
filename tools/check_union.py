"""Check responsive controls, recorded routes, cancellation and worker execution."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from playwright.sync_api import sync_playwright


def check(page, url, screenshot, bank):
    errors = []
    page.on('pageerror', lambda exc: errors.append(str(exc)))
    page.goto(url)
    page.locator('#layers button').first.wait_for()
    for width in [320,390,1280]:
        page.set_viewport_size(dict(width=width, height=960))
        for key, depth in [('spanish',8),('compiler',16)]:
            page.select_option('#case', key)
            for host in ['node','chrome']:
                page.select_option('#host', host)
                assert page.locator('#layers button').count() == depth
                assert page.locator('#matrix i').count() == 256
                assert page.locator('#bars .track').count() == 4
                page.locator('#layers button').first.click()
                assert 'dense' in page.inner_text('#trace')
                page.locator('#layers button').last.click()
                assert page.locator('#matrix .pred').count() == 1
                assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
    if screenshot:
        page.screenshot(path=screenshot, full_page=True)
    page.click('#run')
    page.click('#stop')
    assert 'Stopped' in page.inner_text('#note')
    if bank:
        page.set_input_files('#file',bank)
    page.click('#run')
    page.wait_for_function("document.querySelector('#stop').hidden", timeout=300000)
    print(page.inner_text('#note'))
    assert 'All routes and output bits matched' in page.inner_text('#note')
    assert not errors, errors


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--url')
    p.add_argument('--screenshot')
    p.add_argument('--bank')
    args = p.parse_args()
    with ThreadingHTTPServer(('127.0.0.1', 0), partial(SimpleHTTPRequestHandler, directory='docs')) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel='chrome', headless=True)
            check(browser.new_page(), args.url or f'http://127.0.0.1:{server.server_port}/union.html',
                  args.screenshot, args.bank)
            browser.close()
        server.shutdown()

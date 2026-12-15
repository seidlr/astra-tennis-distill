"""Drive the same UI for verification and for time-stamped film plates."""
import json
import os
from pathlib import Path
import sys
from threading import Thread
from time import monotonic

from playwright.sync_api import sync_playwright
from server.__main__ import create_server
from server.runner import VARIANTS

OUT = Path("out/recording")
READY = '#sources[aria-busy="false"]'


def record(page, name, duration, until=None):
    """Store real Chrome frames with actual capture times, independent of capture FPS."""
    samples = []
    start = monotonic()
    while True:
        before = monotonic()
        filename = f"{name}-{len(samples):05d}.jpg"
        page.screenshot(path=OUT / filename, quality=94, type="jpeg")
        samples.append([(before+monotonic())/2-start, filename])
        if until and page.locator(until).count():
            break
        if monotonic()-start >= duration:
            assert not until, f"{name} recording timed out"
            break
    (OUT / f"{name}.json").write_text(json.dumps(samples))
    print(name, len(samples), "frames", round(samples[-1][0], 2), "s", flush=True)


def wait(page, expression, timeout=10000):
    deadline=monotonic()+timeout/1000
    while not page.evaluate(expression):
        if monotonic()>deadline:
            raise TimeoutError(expression)
        page.wait_for_timeout(50)


def drive(browser, url, test):
    errors, requests, results = [], [], []
    page = browser.new_page(viewport={"width": 1440, "height": 940}, device_scale_factor=1)
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on("console", lambda msg: errors.append(msg.text) if msg.type=="error" else None)
    page.on("request", lambda req: requests.append(req.url) if req.method=="POST" else None)
    page.set_default_timeout(120000)
    page.goto(url)
    page.wait_for_selector(READY)
    wait(page, "film.readyState>=2")
    page.locator('#film').evaluate("v=>{v.currentTime=8.2}")
    wait(page, "!film.seeking")
    page.wait_for_timeout(200)
    assert page.locator(".mark").count() and page.locator("#chapters button").count()
    page.screenshot(path=OUT / "desktop.png", full_page=True)
    print('Chrome ready', browser.version, flush=True)
    if test:
        page.locator("#live").click()
        assert "CONFIRM=1" in page.inner_text("dialog") and not requests
        page.locator("dialog button").click()
        page.locator(".mark").first.click()
        wait(page, "!film.paused")
        page.locator("#stop").click()
        page.locator("#rotate").click()
        page.locator("#reset").click()
        page.locator("#chapters button").nth(3).click()
        wait(page, "!film.paused")
        page.locator("#play").click()
        for width in (390, 768, 1120, 1280, 1440):
            page.set_viewport_size(dict(width=width, height=940))
            page.wait_for_timeout(200)
            page.screenshot(path=OUT / f"width-{width}.png", full_page=True)
            assert page.evaluate("document.body.scrollWidth<=innerWidth"), width
        page.locator('#files').set_input_files(['app/clip.mp4','astra/detections.json'])
        wait(page, "document.querySelector('#source').textContent==='detections.json'")
    else:
        page.screenshot(path="media/hero.png", full_page=True)
        page.click('#play')
        record(page,'rally',7)
        page.click('#play')
    for key in (['astra', *VARIANTS] if test else ['astra','precise','fast']):
        page.click('#'+key)
        page.mouse.move(0,0)
        assert not page.locator('.mark,#chapters button').count(), key
        if not test:
            record(page,key,120,READY)
        page.wait_for_selector(READY)
        assert not page.is_visible('#error'), page.inner_text('#error')
        assert page.locator(".mark").count() and page.locator("#chapters button").count()
        if key=='astra':
            assert page.locator('#log li').count()>=303
            assert '629.5' in page.inner_text('#metrics')
            page.screenshot(path=OUT / "replay.png", full_page=True)
        else:
            assert '18/18' in page.inner_text('#metrics') and '19/19' in page.inner_text('#metrics')
            if test:
                page.check('#ghost')
                assert page.locator('.lane i').count()
                page.uncheck('#ghost')
        print(key,page.inner_text('#metrics'), flush=True)
        results.append([key,page.inner_text('#metrics')])
        if not test:
            page.screenshot(path=OUT / (key+'-done.jpg'),quality=95)
    if test:
        (OUT/'singles.json').write_text(json.dumps(results,indent=2,ensure_ascii=False))
        assert len(requests)==len(VARIANTS)
    page.click('#race')
    page.mouse.move(0,0)
    page.wait_for_selector('tr.running')
    page.screenshot(path=OUT/'measuring.png')
    wait(page, "document.querySelector('#source').textContent==='Race replay'",timeout=180000)
    print("Race replay", flush=True)
    if not test:
        record(page,'race',120,READY)
    page.wait_for_selector(READY)
    assert page.locator('tr.done').count()==7
    assert '100×' in page.inner_text('#raceClock')
    assert len(requests)==(12 if test else 8)
    print(page.inner_text('table'), flush=True)
    page.screenshot(path=OUT/'score.png')
    if test:
        page.click('#close')
        assert page.locator('.mark').count()
    assert not errors, errors
    print("No browser errors", flush=True)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    with create_server(8796) as server, sync_playwright() as pw:
        thread=Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            home=str(Path(".cache/home").resolve())
            browser=pw.chromium.launch(channel="chrome",env={**os.environ,"HOME":home,"CFFIXED_USER_HOME":home})
            try:
                drive(browser,"http://127.0.0.1:8796/",'--test' in sys.argv)
            finally:
                browser.close()
        finally:
            server.shutdown()
            thread.join()


if __name__=="__main__":
    main()

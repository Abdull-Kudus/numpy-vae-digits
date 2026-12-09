"""Headless smoke test of index.html: load it, decode a few points, take a screenshot.

    pip install playwright && playwright install chromium   # one-off, optional
    python scripts/check_page.py [--shot assets/explorer.png]
"""
import argparse
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shot")
    ap.add_argument("--dark", action="store_true")
    args = ap.parse_args()
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROME") or None)
        page = browser.new_page(viewport={"width": 1040, "height": 900}, device_scale_factor=2,
                                color_scheme="dark" if args.dark else "light")
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: m.type == "error" and errors.append(m.text))
        page.goto((ROOT / "index.html").as_uri())
        # decode the median code of every class and read back the 8x8 output
        res = page.evaluate("""() => window.__explorer.centers.map((c) => {
            window.__explorer.setZ(c);
            const d = document.getElementById('out').getContext('2d').getImageData(0, 0, 8, 8).data;
            let ink = 0; for (let i = 0; i < 64; i++) ink += 255 - d[i * 4];
            return { z: c, ink: ink / 64 / 255 }; })""")
        for d, r in enumerate(res):
            print(f"class {d}: median z=({r['z'][0]:+.2f}, {r['z'][1]:+.2f})  mean ink {r['ink']:.2f}")
        if args.shot:
            page.evaluate("() => { document.querySelectorAll('.chip')[6].click(); window.__explorer.setZ(window.__explorer.centers[6]); }")
            page.screenshot(path=args.shot, full_page=True)
        print("page errors:", errors or "none")
        browser.close()


if __name__ == "__main__":
    main()

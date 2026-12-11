#!/usr/bin/env python3
"""Spawn multiple headless Chromium workers for faster evaluation.
Requires: pip install playwright && playwright install chromium
"""
import argparse, asyncio, os
from playwright.async_api import async_playwright

async def worker(i, url):
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()
        await page.goto(f"{url}?auto=1&headless=1")
        print(f"[worker {i}] started", flush=True)
        try:
            while True:
                await asyncio.sleep(60)
        finally:
            await browser.close()

async def main(args):
    url = args.url.rstrip("/")
    await asyncio.gather(*[worker(i, url) for i in range(args.workers)])

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--workers", type=int, default=4)
    asyncio.run(main(p.parse_args()))

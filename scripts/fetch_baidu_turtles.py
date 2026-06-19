# scripts/fetch_baidu_turtles.py
"""抓百度图片做识别可分性验证（个人验证用，不二次分发）。
用法: python scripts/fetch_baidu_turtles.py --out samples/real --per 10
需要 Playwright: source ~/.venv/playwright/bin/activate （见 CLAUDE.md）
依赖: pip install playwright httpx && python -m playwright install chromium

抓取策略：用 image.baidu.com 的 acjson JSON 接口拿候选 URL（比解析 DOM 稳），
Playwright 仅在接口被风控时作为兜底。每个 query 存为 samples/real/<query>/。
"""
import argparse
import asyncio
import sys
from pathlib import Path
from urllib.parse import quote

import httpx

# query → 目录名（每个当作一只/一类龟）。可按需增减。
QUERIES = {
    "巴西龟": "red-eared-slider",
    "草龟": "chinese-pond-turtle",
    "黄缘闭壳龟": "yellow-margined-box-turtle",
    "地图龟": "map-turtle",
}

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"


async def fetch_acjson(client, word, pn, rn=30):
    url = (f"https://image.baidu.com/search/acjson?tn=resultjson_com&logid=1"
           f"&word={quote(word)}&pn={pn}&rn={rn}&ie=utf-8&oe=utf-8&ct=201326592")
    r = await client.get(url, headers={"User-Agent": UA})
    if r.status_code != 200:
        return []
    try:
        return r.json().get("data", [])
    except Exception:
        return []


async def fetch_via_playwright(word, per):
    """acjson 风控时的浏览器兜底：加载搜索页，滚屏，收 img src。"""
    from playwright.async_api import async_playwright
    out = []
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        page = await browser.new_page(user_agent=UA)
        await page.goto(f"https://image.baidu.com/search/index?tn=baiduimage&word={quote(word)}")
        for _ in range(4):
            await page.mouse.wheel(0, 3000)
            await page.wait_for_timeout(800)
        srcs = await page.eval_on_selector_all(
            "img.main_img, img",
            "els => els.map(e => e.src).filter(u => u && u.startsWith('http'))"
        )
        await browser.close()
    seen = set()
    for s in srcs:
        if s not in seen:
            seen.add(s)
            out.append(s)
        if len(out) >= per:
            break
    return out


async def collect_urls(word, per):
    urls = []
    async with httpx.AsyncClient(timeout=20, follow_redirects=True, headers={"User-Agent": UA}) as client:
        for pn in (0, 30, 60, 90):
            if len(urls) >= per:
                break
            for item in await fetch_acjson(client, word, pn):
                u = item.get("objURL") or item.get("thumbURL") or item.get("middleURL")
                if u and u.startswith("http"):
                    urls.append(u)
                if len(urls) >= per:
                    break
    if len(urls) < per:                                  # 风控兜底
        print(f"  acjson 命中不足({len(urls)})，回退 Playwright 浏览器抓取…", file=sys.stderr)
        urls = (urls + await fetch_via_playwright(word, per))[:per]
    return urls[:per]


async def download(client, url, dest):
    try:
        r = await client.get(url, headers={"User-Agent": UA})
        if r.status_code != 200 or len(r.content) < 2000:    # 过滤占位小图
            return False
        suffix = ".jpg"
        for s in (".jpg", ".jpeg", ".png", ".webp"):
            if s in url.lower():
                suffix = s
                break
        dest.with_suffix(suffix).write_bytes(r.content)
        return True
    except Exception:
        return False


async def run(out_root, per):
    out_root = Path(out_root)
    async with httpx.AsyncClient(timeout=20, follow_redirects=True) as client:
        for word, dirname in QUERIES.items():
            dest_dir = out_root / dirname
            dest_dir.mkdir(parents=True, exist_ok=True)
            urls = await collect_urls(word, per)
            n = 0
            for u in urls:
                if await download(client, u, dest_dir / f"{dirname}_{n}"):
                    n += 1
            print(f"{word} → {dest_dir.name}/  ({n} 张)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="samples/real")
    ap.add_argument("--per", type=int, default=10)
    args = ap.parse_args()
    asyncio.run(run(args.out, args.per))


if __name__ == "__main__":
    main()

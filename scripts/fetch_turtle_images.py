# scripts/fetch_turtle_images.py
"""抓必应(Bing)图片做识别可分性验证（个人验证用，不二次分发）。
用法: python scripts/fetch_turtle_images.py --out samples/real --per 10
依赖: pip install playwright httpx && python -m playwright install chromium

说明：百度 image acjson 接口被反爬拦截（"Forbid spider access"），改用必应图片搜索 +
Playwright 渲染。从搜索结果 a.iusc 元素的 m 属性(JSON)里抽 murl(原图 URL)。
"""
import argparse
import asyncio
import json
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
    "鳄龟": "snapping-turtle",
    "长颈龟": "long-neck-turtle",
    "猪鼻龟": "pig-nosed-turtle",
    "锦龟": "painted-turtle",
}

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"


async def collect_urls_bing(word, per):
    """必应图片搜索：渲染搜索页，滚屏加载，从 a.iusc 的 m 属性抽 murl(原图)+turl(缩略)。
    返回 [(murl, turl), ...]，原图优先下载、缩略兜底。"""
    from playwright.async_api import async_playwright
    out = []
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        page = await browser.new_page(user_agent=UA)
        url = f"https://cn.bing.com/images/search?q={quote(word)}&form=HDRSC2&first=1"
        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=20000)
        except Exception as e:
            print(f"  bing load warn: {e}", file=sys.stderr)
        for _ in range(20):
            await page.mouse.wheel(0, 2500)
            await page.wait_for_timeout(500)
        ms = await page.eval_on_selector_all(
            "a.iusc",
            "els => els.map(e => e.getAttribute('m')).filter(x => x)"
        )
        await browser.close()
    seen = set()
    for m in ms:
        try:
            d = json.loads(m)
            murl = d.get("murl")
            turl = d.get("turl")
        except Exception:
            murl = turl = None
        key = murl or turl
        if key and key not in seen:
            seen.add(key)
            out.append((murl, turl))
        if len(out) >= per:
            break
    return out


async def _fetch(client, url):
    try:
        r = await client.get(url, headers={"User-Agent": UA}, timeout=15)
        if r.status_code == 200 and len(r.content) >= 1500:
            return r.content
    except Exception:
        pass
    return None


async def download(client, murl, turl, dest):
    """优先下原图 murl；失败回退缩略 turl（Bing CDN，防盗链无忧，但分辨率低）。"""
    for u in (murl, turl):
        if not u or not u.startswith("http"):
            continue
        content = await _fetch(client, u)
        if content:
            suffix = ".jpg"
            low = u.lower()
            for s in (".jpg", ".jpeg", ".png", ".webp"):
                if s in low:
                    suffix = s
                    break
            dest.with_suffix(suffix).write_bytes(content)
            return True
    return False


async def run(out_root, per):
    out_root = Path(out_root)
    async with httpx.AsyncClient(timeout=20, follow_redirects=True) as client:
        for word, dirname in QUERIES.items():
            dest_dir = out_root / dirname
            dest_dir.mkdir(parents=True, exist_ok=True)
            pairs = await collect_urls_bing(word, per)
            n = 0
            for murl, turl in pairs:
                if await download(client, murl, turl, dest_dir / f"{dirname}_{n}"):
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

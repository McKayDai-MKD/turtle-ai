# scripts/vlm_pairwise_poc.py
"""Kimi(kimi-k2.5) pairwise 同一个体判别 POC：VLM 能否把 CLIP 搞混的 C↔D 拆开。
配对：同个体(A/B/C/D 自配) + CLIP混淆异个体(C-D, B-D) + 清晰不同(A-C, sanity)。
并发调 /v1/messages（image 块）。token 从 KIMI_AUTH_TOKEN 读（不落盘）。
用法: KIMI_AUTH_TOKEN=... python scripts/vlm_pairwise_poc.py
"""
import asyncio
import base64
import json
import os
import re
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import cv2
import httpx

from turtle_ai.config import KIMI_BASE_URL

PHOTOS = Path("/home/mckay/turtle-service/docs/photos")
MODEL = "kimi-k2.5"
MAXPX, Q = 768, 80
CONCURRENCY = 6
PER_SAME = 5          # 每个同个体配对数
PER_CROSS = 6         # 每个异个体配对数
PER_SANITY = 3

PROMPT = ("你是乌龟个体识别专家。以上是两张乌龟背甲俯视照片。判断它们是否为【同一个体】(不是同种)。"
          "依据个体特异标记(特定位置的斑/疤/色块/花纹细节)，而非整体颜色/壳型(同种龟本就接近)。"
          "若不确定就给低 confidence。只返回 JSON: "
          "{\"same\": true或false, \"confidence\": 0.0-1.0, \"reason\": \"简短中文依据\"}。")

_cache = {}


def img_b64(path):
    if str(path) not in _cache:
        img = cv2.imread(str(path))
        h, w = img.shape[:2]
        s = MAXPX / max(h, w)
        if s < 1:
            img = cv2.resize(img, (int(w * s), int(h * s)))
        _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, Q])
        _cache[str(path)] = base64.b64encode(buf).decode()
    return _cache[str(path)]


def files(name):
    d = PHOTOS / name
    return sorted(d.glob("*.jpg")) + sorted(d.glob("*.JPG"))


def build_pairs():
    out = []  # (label, expected_same, p1, p2)
    for n in ["龟A", "龟B", "龟C", "龟D"]:
        fs = files(n)
        for p1, p2 in list(combinations(fs[:8], 2))[:PER_SAME]:
            out.append((f"{n}-{n}", True, p1, p2))
    # CLIP 混淆的异个体
    for n1, n2 in [("龟C", "龟D"), ("龟B", "龟D")]:
        a, b = files(n1), files(n2)
        for i in range(PER_CROSS):
            out.append((f"{n1}-{n2}[混淆]", False, a[i % len(a)], b[(i + 1) % len(b)]))
    # 清晰不同（sanity：A 最独特）
    a, c = files("龟A"), files("龟C")
    for i in range(PER_SANITY):
        out.append(("龟A-龟C[清晰]", False, a[i], c[(i + 2) % len(c)]))
    return out


async def ask(client, token, p1, p2):
    payload = {
        "model": MODEL, "max_tokens": 256, "temperature": 0,
        "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": img_b64(p1)}},
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": img_b64(p2)}},
            {"type": "text", "text": PROMPT}]}],
    }
    headers = {"Authorization": f"Bearer {token}", "anthropic-version": "2023-06-01",
               "content-type": "application/json"}
    try:
        r = await client.post(KIMI_BASE_URL.rstrip("/") + "/v1/messages",
                              headers=headers, json=payload, timeout=90)
    except Exception as e:
        return {"err": repr(e)}
    if r.status_code != 200:
        return {"err": f"HTTP {r.status_code}: {r.text[:120]}"}
    for blk in r.json().get("content", []):
        if blk.get("type") == "text":
            m = re.search(r"\{.*\}", blk["text"], re.S)
            if m:
                try:
                    d = json.loads(m.group(0))
                    return {"same": bool(d.get("same")), "conf": float(d.get("confidence", 0)),
                            "reason": d.get("reason", "")[:60]}
                except json.JSONDecodeError:
                    pass
    return {"err": "no json"}


async def main():
    token = os.environ.get("KIMI_AUTH_TOKEN")
    if not token:
        print("NO KIMI_AUTH_TOKEN"); sys.exit(1)
    pairs = build_pairs()
    print(f"=== Kimi {MODEL} pairwise 同一个体判别（{len(pairs)} 对，并发 {CONCURRENCY}）===\n")
    sem = asyncio.Semaphore(CONCURRENCY)
    results = {}

    async with httpx.AsyncClient() as client:
        async def run(i, label, exp, p1, p2):
            async with sem:
                res = await ask(client, token, p1, p2)
                res["exp"] = exp
                results.setdefault(label, []).append(res)
                tag = ("same" if res.get("same") else "diff") if "same" in res else "ERR"
                flag = "✓" if res.get("same") == exp else "✗"
                print(f"  [{i:2d}] {label:14s} 期望{'同' if exp else '异'} → {tag} "
                      f"({res.get('conf', '-')}) {flag}  {res.get('reason', res.get('err', ''))[:50]}")

        await asyncio.gather(*[run(i, *p) for i, p in enumerate(pairs)])

    print("\n=== 汇总（正确率：同个体应判 same，异个体应判 diff）===")
    tot_hit = tot_n = 0
    for label in ["龟A-龟A", "龟B-龟B", "龟C-龟C", "龟D-龟D",
                  "龟A-龟C[清晰]", "龟B-龟D[混淆]", "龟C-龟D[混淆]"]:
        rs = [r for r in results.get(label, []) if "same" in r]
        errs = [r for r in results.get(label, []) if "err" in r]
        hit = sum(1 for r in rs if r["same"] == r["exp"])
        n = len(rs)
        conf = sum(r["conf"] for r in rs) / n if n else 0
        tot_hit += hit; tot_n += n
        extra = f"  (+{len(errs)} 出错)" if errs else ""
        print(f"  {label:14s} {hit}/{n} 正确  conf均值 {conf:.2f}{extra}")
    print(f"\n  总判别准确率 {tot_hit}/{tot_n} = {tot_hit/tot_n:.0%}" if tot_n else "  无有效结果")

    print("\n=== C↔D 混淆对的理由样本（看是否 confabulation）===")
    for r in results.get("龟C-龟D[混淆]", [])[:6]:
        print(f"  same={r.get('same')} conf={r.get('conf')}  {r.get('reason', r.get('err', ''))}")


if __name__ == "__main__":
    asyncio.run(main())

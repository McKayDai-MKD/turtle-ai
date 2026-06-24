# scripts/vlm_probe.py
"""探针：验证 Kimi(kimi-k2.6→回退 kimi-k2.5) 能否看图、能否判别 C↔D。
token 从环境变量 KIMI_AUTH_TOKEN 读（调用方注入，不落盘/不打印）。
用法: KIMI_AUTH_TOKEN=... python scripts/vlm_probe.py
"""
import base64
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import cv2
import httpx

from turtle_ai.config import KIMI_BASE_URL

PHOTOS = Path("/home/mckay/turtle-service/docs/photos")


def img_b64(path, maxpx=768, q=80):
    img = cv2.imread(str(path))
    h, w = img.shape[:2]
    s = maxpx / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)))
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return base64.b64encode(buf).decode()


def ask(token, model, blocks_text, imgs):
    content = []
    for b in imgs:
        content.append({"type": "image", "source": {"type": "base64",
                         "media_type": "image/jpeg", "data": b}})
    content.append({"type": "text", "text": blocks_text})
    payload = {"model": model, "max_tokens": 512,
               "messages": [{"role": "user", "content": content}]}
    r = httpx.post(KIMI_BASE_URL.rstrip("/") + "/v1/messages",
                   headers={"Authorization": f"Bearer {token}",
                            "anthropic-version": "2023-06-01",
                            "content-type": "application/json"},
                   json=payload, timeout=90)
    return r.status_code, r.text


PROMPT = ("你是乌龟个体识别专家。以上是两张乌龟背甲俯视照片。判断它们是否为【同一个体】(不是同种)。"
          "依据个体特异标记(特定位置的斑/疤/色块/花纹细节)，而非整体颜色/壳型(同种龟本就接近)。"
          "只返回 JSON: {\"same\": true或false, \"confidence\": 0.0-1.0, \"reason\": \"简短中文依据\"}。")


def main():
    token = os.environ.get("KIMI_AUTH_TOKEN")
    if not token:
        print("NO KIMI_AUTH_TOKEN in env"); sys.exit(1)
    c = sorted((PHOTOS / "龟C").glob("*.jpg")) + sorted((PHOTOS / "龟C").glob("*.JPG"))
    d = sorted((PHOTOS / "龟D").glob("*.jpg")) + sorted((PHOTOS / "龟D").glob("*.JPG"))
    pairs = {"C-vs-D 异(应different)": (c[0], d[0]),
             "C-vs-C 同(应same)": (c[0], c[1])}
    chosen = None
    for model in ["kimi-k2.6", "kimi-k2.5"]:
        print(f"\n######## model = {model} ########")
        ok = True
        for label, (p1, p2) in pairs.items():
            print(f"\n--- {label}: {p1.name} / {p2.name} ---")
            try:
                sc, txt = ask(token, model, PROMPT, [img_b64(p1), img_b64(p2)])
            except Exception as e:
                print("ERR", repr(e)); ok = False; break
            print(f"HTTP {sc}")
            print(txt[:900])
            if sc != 200:
                ok = False; break
        if ok:
            chosen = model
            break
    print(f"\n>>> 可用模型: {chosen or '无（kimi-k2.6 和 kimi-k2.5 都失败）'}")


if __name__ == "__main__":
    main()

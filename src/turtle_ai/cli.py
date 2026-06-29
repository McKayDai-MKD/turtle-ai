# src/turtle_ai/cli.py
"""turtleai CLI."""
import click

from .config import DB_PATH, MIN_DISCOVER_OBS, VIDEO_EVERY, MATCH_THRESHOLD


# --- factories (overridable in tests) ---
def _make_detector():
    from .detector import TurtleDetector
    return TurtleDetector()


def _make_embedder():
    from .embedder import make_embedder
    return make_embedder()


def _open_pool():
    from .pool import Pool
    return Pool(DB_PATH)


def _make_localizer():
    from .sift import SIFTExtractor
    return SIFTExtractor()


def _make_app():
    from .api import create_app
    return create_app()


@click.group()
def cli():
    """乌龟 AI 识别 MVP。"""


@cli.command()
def bootstrap():
    """下载/缓存模型权重（国内默认走 hf-mirror）。"""
    from .bootstrap import ensure_models
    st = ensure_models()
    click.echo(st.message)
    if not (st.clip_ok and st.yolo_ok):
        raise click.ClickException("部分模型未就绪，详见上方提示")


@cli.command()
@click.argument("name")
@click.argument("images", nargs=-1, type=click.Path())
@click.option("--replace", is_flag=True, help="先清空同名再注册")
def register(name, images, replace):
    """注册一只龟（多张背甲图）。"""
    if not images:
        raise click.ClickException("至少提供一张图片")
    det, emb, loc = _make_detector(), _make_embedder(), _make_localizer()
    reg_pool = _open_pool()
    from .registry import Registry
    reg = Registry(reg_pool)
    vecs, sifts, colors = [], [], []
    from .color import color_fingerprint
    with reg_pool:
        for img in images:
            ds = det.detect(img)
            if not ds:
                click.echo(f"warn: {img} 未检测到龟，跳过", err=True)
                continue
            if len(ds) > 1:
                click.echo(f"warn: {img} 检测到 {len(ds)} 只龟，取置信度最高的一只（一次只注册一只）", err=True)
            d = max(ds, key=lambda x: x.conf)
            vecs.append(emb.embed(d))
            if loc is not None:
                sifts.append(loc.extract(d))      # (pts,des) 或 (None,None)
            colors.append(color_fingerprint(d.crop))
        if not vecs:
            raise click.ClickException("no turtle detected in any image")
        reg.register(name, vecs, sifts=sifts or None, replace=replace, color_fps=colors)
        # 旧 CLIP 嵌入器需训 ArcFace 头做判别投影；新骨干(TurtleEmbedder)自带判别，跳过
        if getattr(emb, "needs_head", True):
            named = reg_pool.named_vectors()
            if len(named) >= 2:
                from .head import train_head, save_head
                from .config import HEAD_PATH
                save_head(train_head(named), HEAD_PATH)
                click.echo(f"已更新个体识别嵌入（{len(named)} 只龟，{sum(len(v) for v in named.values())} 向量）")
    click.echo(f"已注册 {name} ({len(vecs)} 向量)")


@cli.command()
@click.argument("source", type=click.Path())
@click.option("--out", type=click.Path(), help="标注图/视频输出路径")
@click.option("--every", default=VIDEO_EVERY, show_default=True, help="视频每 N 帧取一帧")
def recognize(source, out, every):
    """识别图/视频中的龟。"""
    import cv2
    from .pipeline import recognize as run_recognize
    from .annotate import draw
    det, emb = _make_detector(), _make_embedder()
    use_backbone = not getattr(emb, "needs_head", True)
    # 旧 CLIP 嵌入器需 ArcFace 头投影；新骨干(TurtleEmbedder)自带判别，head=None
    head = None
    if not use_backbone:
        from .config import HEAD_PATH
        from .head import load_head
        head = load_head(HEAD_PATH) if HEAD_PATH.exists() else None
    # 新骨干：纯嵌入最近邻（SIFT 跨域不可靠，禁用）；旧 CLIP：SIFT 优先回退 CLIP
    loc = None if use_backbone else _make_localizer()
    from .config import EMBED_BACKBONE_THRESHOLD, EMBED_BACKBONE_MARGIN
    thr = EMBED_BACKBONE_THRESHOLD if use_backbone else MATCH_THRESHOLD
    margin = EMBED_BACKBONE_MARGIN if use_backbone else 0.0   # 骨干开集拒识
    pool = _open_pool()
    with pool:
        if source.lower().endswith((".mp4", ".mov", ".avi")):
            cap = cv2.VideoCapture(source)
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % every == 0:
                    recs = run_recognize(frame, det, emb, pool, head=head,
                                         localizer=loc, threshold=thr, min_margin=margin,
                                         log=False)
                    for r in recs:
                        click.echo(_fmt(r))
                idx += 1
            cap.release()
            click.echo("(视频处理完成)")
        else:
            recs = run_recognize(source, det, emb, pool, head=head,
                                 localizer=loc, threshold=thr, min_margin=margin,
                                 log=False)
            if not recs:
                click.echo("未检测到龟")
            for r in recs:
                click.echo(_fmt(r))
            if out:
                draw(source, recs, out_path=out)
                click.echo(f"标注图已保存: {out}")


@cli.command(name="list")
def list_cmd():
    """列出已命名龟与已发现簇。"""
    pool = _open_pool()
    with pool:
        named = pool.list_named()
        clusters = pool.list_clusters()
    if named:
        click.echo("已命名:")
        for n, c in named:
            click.echo(f"  {n} ({c} 观测)")
    if clusters:
        click.echo("已发现簇:")
        for lab, c in clusters:
            click.echo(f"  #{lab} ({c} 观测)")
    if not named and not clusters:
        click.echo("(空)")


@cli.command()
@click.argument("name")
def forget(name):
    """删除一只已命名龟。"""
    pool = _open_pool()
    with pool:
        n = pool.forget(name)
    click.echo(f"已删除 {name} ({n} 观测)")


@cli.command(name="discover")
@click.argument("folder", required=False, type=click.Path(exists=True))
@click.option("--min-obs", default=MIN_DISCOVER_OBS, show_default=True)
def discover_cmd(folder, min_obs):
    """对未命名观测聚类，发现个体（可先喂一个图片文件夹入库）。"""
    from .pipeline import discover
    pool = _open_pool()
    with pool:
        if folder:
            det, emb = _make_detector(), _make_embedder()
            from pathlib import Path
            imgs = sorted(p for p in Path(folder).iterdir()
                          if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
            for img in imgs:
                for d in det.detect(str(img)):
                    pool.append(emb.embed(d), ts=None, source=str(img), box=d.box)
        mat, _ = pool.unnamed()
        if len(mat) < min_obs:
            click.echo(f"观测太少({len(mat)})，需 ≥{min_obs}，多跑一会/多喂图再来")
            return
        from .config import DATA_DIR
        res = discover(pool, out_dir=DATA_DIR / "discover", min_obs=min_obs)
        click.echo(f"发现 {res.n_clusters} 只龟" + ("（另有噪声）" if -1 in res.labels else ""))
        for lab, c in pool.list_clusters():
            click.echo(f"  #{lab} ({c} 观测)")
        click.echo("用 `turtleai name #<号> <名字>` 命名")


@cli.command(name="name")
@click.argument("cluster")
@click.argument("name")
def name_cmd(cluster, name):
    """把某个簇命名为某只龟（回填历史观测）。"""
    label = int(str(cluster).lstrip("#"))
    pool = _open_pool()
    with pool:
        n = pool.assign_name(label, name)
    if n == 0:
        raise click.ClickException(f"簇 #{label} 不存在；用 `turtleai list` 查看当前簇号")
    click.echo(f"已把 #{label} 命名为 {name}（{n} 观测回填）")


@cli.command()
@click.option("--turtle", default=None, help="仅报告某只龟")
@click.option("--since", default=None, help="时间窗起（ISO 日期/时间，如 2026-06-18）")
@click.option("--out", type=click.Path(), default=None, help="同时存为 markdown 文件")
@click.option("--no-llm", is_flag=True, help="强制走离线 stub，不调 Kimi")
def report(turtle, since, out, no_llm):
    """生成龟状态报告（结构化统计 → Kimi 人话；无 key 走离线 stub）。"""
    from .analyst import summarize, build_report, render_markdown
    from .llm import make_client
    pool = _open_pool()
    with pool:
        stats = summarize(pool, since=since)
        if turtle:
            stats["turtles"] = [t for t in stats["turtles"] if t["name"] == turtle]
        if not stats["turtles"] and not stats["unnamed_clusters"]:
            click.echo("(无观测，先 register/discover 再 report)")
            return
        client = make_client(no_llm=no_llm)
        rep = build_report(stats, client)
        md = render_markdown(rep)
        if getattr(client, "is_stub", False):
            md = "（离线统计模式，未经 LLM 润色）\n\n" + md
    click.echo(md)
    if out:
        from pathlib import Path
        Path(out).write_text(md, encoding="utf-8")
        click.echo(f"报告已保存: {out}")


@cli.command()
@click.option("--host", default="0.0.0.0", show_default=True)
@click.option("--port", default=8000, type=int, show_default=True)
def serve(host, port):
    """启动 B2B HTTP API（需 pip -e .[api] 装 fastapi/uvicorn）。"""
    import uvicorn
    from .config import API_PREFIX
    click.echo(f"serving turtle-ai API on http://{host}:{port}{API_PREFIX}")
    uvicorn.run(_make_app(), host=host, port=port)


def _fmt(r):
    nm = r.name if r.name else "unknown"
    return f"{nm} {r.score:.2f}"


if __name__ == "__main__":
    cli()

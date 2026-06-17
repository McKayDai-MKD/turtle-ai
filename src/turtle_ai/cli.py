# src/turtle_ai/cli.py
"""turtleai CLI."""
import click

from .config import DB_PATH, MIN_DISCOVER_OBS, VIDEO_EVERY


# --- factories (overridable in tests) ---
def _make_detector():
    from .detector import TurtleDetector
    return TurtleDetector()


def _make_embedder():
    from .embedder import CarapaceEmbedder
    return CarapaceEmbedder()


def _open_pool():
    from .pool import Pool
    return Pool(DB_PATH)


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
    det, emb = _make_detector(), _make_embedder()
    reg_pool = _open_pool()
    from .registry import Registry
    reg = Registry(reg_pool)
    vecs = []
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
        if not vecs:
            raise click.ClickException("no turtle detected in any image")
        reg.register(name, vecs, replace=replace)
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
                    recs = run_recognize(frame, det, emb, pool)
                    for r in recs:
                        click.echo(_fmt(r))
                idx += 1
            cap.release()
            click.echo("(视频处理完成)")
        else:
            recs = run_recognize(source, det, emb, pool)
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


def _fmt(r):
    nm = r.name if r.name else "unknown"
    return f"{nm} {r.score:.2f}"


if __name__ == "__main__":
    cli()

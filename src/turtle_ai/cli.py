# src/turtle_ai/cli.py
"""turtleai CLI."""
import click

from .config import DB_PATH, MATCH_THRESHOLD, MIN_DISCOVER_OBS, MIN_CLUSTER_SIZE, VIDEO_EVERY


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
    """下载/缓存模型权重。"""
    from .bootstrap import ensure_models
    ensure_models()
    click.echo("models ready")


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


def _fmt(r):
    nm = r.name if r.name else "unknown"
    return f"{nm} {r.score:.2f}"


if __name__ == "__main__":
    cli()

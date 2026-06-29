# src/turtle_ai/pool.py
"""SQLite observation store. One row per detected turtle embedding."""
import io
import json
import sqlite3
import time
from pathlib import Path
import numpy as np
from .config import DB_PATH, VEC_DIM

SCHEMA = """
CREATE TABLE IF NOT EXISTS observations (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  vector BLOB NOT NULL,
  ts TEXT,
  source TEXT,
  box TEXT,
  individual_name TEXT,
  cluster_label INTEGER,
  sift BLOB,
  color_fp BLOB
);
"""


def _encode(v) -> bytes:
    return np.asarray(v, dtype=np.float32).tobytes()


def _decode(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32).copy()


def _encode_sift(sift) -> bytes | None:
    """sift=(pts[N,2], des[N,128]) → 压缩 bytes（变长 N，np.savez 自带形状）。"""
    if sift is None:
        return None
    pts, des = sift
    buf = io.BytesIO()
    np.savez_compressed(buf, pts=np.asarray(pts, dtype=np.float32), des=np.asarray(des, dtype=np.float32))
    return buf.getvalue()


def _decode_sift(blob: bytes):
    if blob is None:
        return None
    z = np.load(io.BytesIO(blob))
    return z["pts"], z["des"]


class Pool:
    def __init__(self, db_path=DB_PATH):
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.executescript(SCHEMA)
        self._migrate()

    def _migrate(self):
        """老库补 sift / color_fp 列（幂等；ALTER 原子，并发重试 locked）。"""
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(observations)")}
        for col in ("sift", "color_fp"):
            if col in cols:
                continue
            for _ in range(3):
                try:
                    self.conn.execute(f"ALTER TABLE observations ADD COLUMN {col} BLOB")
                    self.conn.commit()
                    break
                except sqlite3.OperationalError as e:
                    if "locked" in str(e).lower():
                        time.sleep(0.2)
                        continue
                    raise

    def close(self):
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def append(self, vector, ts=None, source=None, box=None, individual_name=None,
               cluster_label=None, sift=None, color_fp=None):
        box_json = json.dumps(list(box)) if box is not None else None
        cur = self.conn.execute(
            "INSERT INTO observations(vector,ts,source,box,individual_name,cluster_label,sift,color_fp)"
            " VALUES(?,?,?,?,?,?,?,?)",
            (_encode(vector), ts, source, box_json, individual_name, cluster_label,
             _encode_sift(sift), _encode(color_fp) if color_fp is not None else None),
        )
        self.conn.commit()
        return cur.lastrowid

    def named_vectors(self) -> dict:
        rows = self.conn.execute(
            "SELECT individual_name, vector FROM observations WHERE individual_name IS NOT NULL"
        ).fetchall()
        groups: dict[str, list] = {}
        for name, blob in rows:
            groups.setdefault(name, []).append(_decode(blob))
        return {n: np.stack(v) for n, v in groups.items()}

    def named_sift(self) -> dict:
        """{name: list[(pts, des)]}——仅含已抽出 SIFT 描述子的已命名龟（变长，不能 stack）。
        register 前的老龟没有 sift → 不在此字典，recognize 时回退 CLIP。"""
        rows = self.conn.execute(
            "SELECT individual_name, sift FROM observations "
            "WHERE individual_name IS NOT NULL AND sift IS NOT NULL"
        ).fetchall()
        groups: dict[str, list] = {}
        for name, blob in rows:
            groups.setdefault(name, []).append(_decode_sift(blob))
        return groups

    def named_color(self) -> dict:
        """{name: color_fp[4]}——每只已命名龟的颜色指纹均值（明度/亮区/深斑/饱和）。
        无 color_fp 的老龟不在此字典；recognize 时缺颜色指纹则跳过颜色校验。
        注：曾试范围法(min/max)防同龟光照变化误拒，但龟11/龟12 范围重叠致冲突拒识失效，
        权衡后用均值法（龟间区分优先，误拒风险实测未发生）。"""
        rows = self.conn.execute(
            "SELECT individual_name, color_fp FROM observations "
            "WHERE individual_name IS NOT NULL AND color_fp IS NOT NULL"
        ).fetchall()
        groups: dict[str, list] = {}
        for name, blob in rows:
            groups.setdefault(name, []).append(_decode(blob))
        return {n: np.stack(v).mean(axis=0) for n, v in groups.items()}

    def unnamed(self):
        rows = self.conn.execute(
            "SELECT id, vector, ts, source, box FROM observations WHERE individual_name IS NULL"
        ).fetchall()
        if not rows:
            return np.zeros((0, VEC_DIM), np.float32), []
        mat = np.stack([_decode(r[1]) for r in rows])
        meta = [
            {"id": r[0], "ts": r[2], "source": r[3], "box": tuple(json.loads(r[4])) if r[4] else None}
            for r in rows
        ]
        return mat, meta

    def set_cluster_labels(self, id_to_label: dict):
        self.conn.executemany(
            "UPDATE observations SET cluster_label=? WHERE id=?",
            [(int(lab), i) for i, lab in id_to_label.items()],
        )
        self.conn.commit()

    def assign_name(self, cluster_label: int, name: str) -> int:
        cur = self.conn.execute(
            "UPDATE observations SET individual_name=? WHERE cluster_label=?",
            (name, int(cluster_label)),
        )
        self.conn.commit()
        return cur.rowcount

    def list_clusters(self):
        rows = self.conn.execute(
            "SELECT cluster_label, COUNT(*) FROM observations "
            "WHERE cluster_label IS NOT NULL AND cluster_label>=0 "
            "GROUP BY cluster_label ORDER BY cluster_label"
        ).fetchall()
        return [(r[0], r[1]) for r in rows]

    def list_named(self):
        rows = self.conn.execute(
            "SELECT individual_name, COUNT(*) FROM observations "
            "WHERE individual_name IS NOT NULL GROUP BY individual_name"
        ).fetchall()
        return [(r[0], r[1]) for r in rows]

    def observation_timeline(self):
        """所有「已命名 + 有 ts」的观测，按入库顺序。供分析师统计；不改表。"""
        rows = self.conn.execute(
            "SELECT individual_name, ts FROM observations "
            "WHERE individual_name IS NOT NULL AND ts IS NOT NULL "
            "ORDER BY id"
        ).fetchall()
        return [{"name": r[0], "ts": r[1]} for r in rows]

    def forget(self, name: str) -> int:
        cur = self.conn.execute("DELETE FROM observations WHERE individual_name=?", (name,))
        self.conn.commit()
        return cur.rowcount

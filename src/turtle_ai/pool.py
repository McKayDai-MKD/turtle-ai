# src/turtle_ai/pool.py
"""SQLite observation store. One row per detected turtle embedding."""
import json
import sqlite3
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
  cluster_label INTEGER
);
"""


def _encode(v) -> bytes:
    return np.asarray(v, dtype=np.float32).tobytes()


def _decode(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32).copy()


class Pool:
    def __init__(self, db_path=DB_PATH):
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.executescript(SCHEMA)

    def close(self):
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def append(self, vector, ts=None, source=None, box=None, individual_name=None, cluster_label=None):
        box_json = json.dumps(list(box)) if box is not None else None
        cur = self.conn.execute(
            "INSERT INTO observations(vector,ts,source,box,individual_name,cluster_label)"
            " VALUES(?,?,?,?,?,?)",
            (_encode(vector), ts, source, box_json, individual_name, cluster_label),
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

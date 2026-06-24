# tests/test_pool.py
import numpy as np
from turtle_ai.pool import Pool


def _v(x):
    v = np.array(x, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_append_and_named_vectors(tmp_path):
    with Pool(tmp_path / "t.sqlite") as p:
        p.append(_v([1, 0]), ts="t1", source="a.jpg", box=(0, 0, 10, 10), individual_name="大壮")
        p.append(_v([0.9, 0.1]), ts="t2", source="a.jpg", individual_name="大壮")
        named = p.named_vectors()
        assert set(named) == {"大壮"}
        assert named["大壮"].shape == (2, 2)


def test_unnamed_excludes_named(tmp_path):
    with Pool(tmp_path / "t.sqlite") as p:
        p.append(_v([1, 0]), ts="t1", individual_name="大壮")
        p.append(_v([0, 1]), ts="t2")                 # unnamed
        mat, meta = p.unnamed()
        assert mat.shape == (1, 2)
        assert meta[0]["ts"] == "t2"


def test_set_labels_and_assign_name_backfills(tmp_path):
    with Pool(tmp_path / "t.sqlite") as p:
        for i in range(4):
            p.append(_v([1, 0]), ts=f"t{i}")
        mat, meta = p.unnamed()
        p.set_cluster_labels({meta[i]["id"]: 0 for i in range(4)})
        n = p.assign_name(0, "大壮")
        assert n == 4
        assert p.named_vectors()["大壮"].shape == (4, 2)


def test_forget_removes_named(tmp_path):
    with Pool(tmp_path / "t.sqlite") as p:
        p.append(_v([1, 0]), ts="t1", individual_name="大壮")
        assert p.forget("大壮") == 1
        assert p.named_vectors() == {}


def test_observation_timeline_named_with_ts(tmp_path):
    with Pool(tmp_path / "t.sqlite") as p:
        p.append(_v([1, 0]), ts="2026-06-19T10:00:00", individual_name="大壮")
        p.append(_v([1, 0]), ts="2026-06-19T11:00:00", individual_name="大壮")
        p.append(_v([0, 1]), ts="2026-06-19T09:00:00")          # 未命名 → 排除
        p.append(_v([1, 0]), source="r.jpg", individual_name="小青")  # ts=None → 排除
        tl = p.observation_timeline()
    names = sorted(t["name"] for t in tl)
    assert names == ["大壮", "大壮"]
    assert all(t["ts"] for t in tl)


# --- SIFT 描述子存储 / 迁移 ---
def test_sift_roundtrip_and_named_sift(tmp_path):
    with Pool(tmp_path / "t.sqlite") as p:
        pts = np.array([[1.0, 2.0], [3.0, 4.0]], np.float32)
        des = np.array([[1.0, 0.0], [0.0, 1.0]], np.float32)
        p.append(_v([1, 0]), individual_name="大壮", sift=(pts, des))
        ns = p.named_sift()
        assert set(ns) == {"大壮"}
        r_pts, r_des = ns["大壮"][0]
        np.testing.assert_array_equal(r_pts, pts)
        np.testing.assert_array_equal(r_des, des)


def test_named_sift_skips_null(tmp_path):
    with Pool(tmp_path / "t.sqlite") as p:
        p.append(_v([1, 0]), individual_name="大壮")            # 无 sift → 跳过
        p.append(_v([0, 1]), individual_name="小青",
                 sift=(np.zeros((2, 2), np.float32), np.zeros((2, 3), np.float32)))
        assert set(p.named_sift()) == {"小青"}


def test_migrates_old_db_adds_sift_column(tmp_path):
    import sqlite3
    db = tmp_path / "old.sqlite"
    conn = sqlite3.connect(db)
    conn.executescript("""CREATE TABLE observations (
      id INTEGER PRIMARY KEY AUTOINCREMENT, vector BLOB NOT NULL, ts TEXT,
      source TEXT, box TEXT, individual_name TEXT, cluster_label INTEGER);""")
    conn.execute("INSERT INTO observations(vector) VALUES(?)", (b"\x00\x00\x80\x3f",))
    conn.commit(); conn.close()
    with Pool(db) as p:                                       # 老库 → 迁移加 sift 列
        cols = {r[1] for r in p.conn.execute("PRAGMA table_info(observations)")}
        assert "sift" in cols
        assert p.list_named() == []                           # 老行仍可读（无 named）
    # 再次打开幂等
    with Pool(db) as p:
        cols = {r[1] for r in p.conn.execute("PRAGMA table_info(observations)")}
    assert "sift" in cols

# tests/test_sift.py
"""match_sift 单元测试：不依赖真实图像，用合成点云+描述子验证 FLANN+Lowe+RANSAC 逻辑。
合成特征由 seed 决定——同 seed 的两张图（点云平移=有效单应、描述子相同）→ 全内点；
不同 seed → 描述子正交 → 0 内点。"""
import numpy as np
import pytest

from turtle_ai.sift import match_sift, SIFTExtractor


def _feat(seed, n=30, dim=128):
    rng = np.random.default_rng(seed)
    pts = (rng.random((n, 2)) * 200).astype(np.float32)
    des = rng.standard_normal((n, dim)).astype(np.float32)
    des /= np.linalg.norm(des, axis=1, keepdims=True) + 1e-9
    return pts, des


def _same_pair():
    """同一只龟两张：同点云平移(有效单应)+相同描述子 → 全 RANSAC 内点。"""
    pts, des = _feat(0)
    return pts, des, pts + 5.0, des


def test_match_sift_same_individual_high_inliers():
    pts_a, des_a, pts_b, des_b = _same_pair()
    r = match_sift(pts_a, des_a, {"大壮": [(pts_b, des_b)]}, min_inliers=12)
    assert r.name == "大壮"
    assert r.score >= 12


def test_match_sift_different_individual_no_match():
    pts_a, des_a = _feat(0)
    pts_b, des_b = _feat(999)                 # 描述子完全不同（正交）
    r = match_sift(pts_a, des_a, {"大壮": [(pts_b, des_b)]}, min_inliers=12)
    assert r.name is None                     # 0 内点 → 不命中 → 回退


def test_match_sift_below_threshold_returns_none_but_reports_score():
    pts_a, des_a, pts_b, des_b = _same_pair()
    r = match_sift(pts_a, des_a, {"大壮": [(pts_b, des_b)]}, min_inliers=1000)
    assert r.name is None                     # 内点够但阈值过高 → 不命中
    assert r.score > 0


def test_match_sift_empty_or_none():
    pts_a, des_a = _feat(0)
    assert match_sift(pts_a, des_a, {}, 12).name is None
    assert match_sift(None, None, {"大壮": [_feat(0)]}, 12).name is None


def test_match_sift_multi_image_takes_max():
    pts_a, des_a, pts_b, des_b = _same_pair()
    weak = _feat(999)
    # 同龟两张 gallery：一张不匹配、一张强匹配 → 取最大那张
    gallery = {"大壮": [(weak[0], weak[1]), (pts_b, des_b)]}
    r = match_sift(pts_a, des_a, gallery, min_inliers=12)
    assert r.name == "大壮"


@pytest.mark.slow
def test_extract_returns_descriptors_on_textured_image():
    import cv2
    img = np.full((256, 256, 3), 128, np.uint8)
    cv2.circle(img, (64, 64), 25, (0, 0, 255), -1)
    cv2.circle(img, (192, 120), 35, (255, 230, 0), -1)
    cv2.rectangle(img, (96, 176), (170, 244), (0, 200, 0), -1)
    pts, des = SIFTExtractor().extract(img)
    assert pts is not None and des is not None
    assert des.shape[1] == 128
    assert len(pts) == len(des)
    assert len(pts) >= 8

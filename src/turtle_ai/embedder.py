# src/turtle_ai/embedder.py
"""龟个体嵌入器。

两个实现：
- TurtleEmbedder（推荐）：ResNet18 冻骨干 + ArcFace 投影 → 128 维。re-ID 正解，
  留一法同域 100%、6 只难分变异龟全分开。开放世界新龟零重训。训练见 scripts/embed_train.py。
- CarapaceEmbedder（旧）：CLIP 512 维。难分变异龟区分不开，仅 fallback/历史兼容。
"""
import numpy as np

from .config import (EMBED_MODEL, EMBED_PRETRAINED, EMBED_BACKBONE_PATH,
                     EMBED_BACKBONE_DIM)


class CarapaceEmbedder:
    """旧 CLIP 嵌入器，512 维。难分变异龟区分不开，仅 fallback。"""

    needs_head = True    # raw CLIP 弱，需 head.py 的 ArcFace 头投影到判别空间

    def __init__(self, model=EMBED_MODEL, pretrained=EMBED_PRETRAINED):
        import cv2
        import torch
        import open_clip
        from PIL import Image
        self._cv2 = cv2
        self._torch = torch
        self._Image = Image
        net, _, preprocess = open_clip.create_model_and_transforms(model, pretrained=pretrained)
        net.eval()
        self.model = net
        self.preprocess = preprocess

    def embed(self, crop_or_detection) -> np.ndarray:
        # Accept either a Detection (has .crop) or a raw BGR ndarray.
        crop_bgr = getattr(crop_or_detection, "crop", crop_or_detection)
        rgb = self._cv2.cvtColor(crop_bgr, self._cv2.COLOR_BGR2RGB)
        pil = self._Image.fromarray(rgb)
        x = self.preprocess(pil).unsqueeze(0)
        with self._torch.no_grad():
            v = self.model.encode_image(x).squeeze(0).float().numpy()
        n = np.linalg.norm(v)
        return (v / n).astype(np.float32) if n > 0 else v.astype(np.float32)

    def embed_batch(self, crops):
        return np.stack([self.embed(c) for c in crops])


class TurtleEmbedder:
    """龟个体嵌入骨干：ResNet18 冻骨干 + ArcFace 投影头 → 128 维归一化嵌入。

    端到端判别嵌入，直接用于最近邻匹配，不再需要 head.py 的 ArcFace 头叠加。
    训练产物 EMBED_BACKBONE_PATH；不存在则抛错（需先跑 scripts/embed_train.py）。
    """

    needs_head = False   # 骨干自带判别，不需 head.py 投影

    def __init__(self, weights=EMBED_BACKBONE_PATH, embed_dim=EMBED_BACKBONE_DIM):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torchvision.models import resnet18, ResNet18_Weights
        from pathlib import Path
        self._torch = torch
        self._F = F
        self._np = np

        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                bb = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
                self.features = nn.Sequential(*list(bb.children())[:-1])
                self.proj = nn.Linear(512, embed_dim)

            def embed(self, x):
                with torch.no_grad():
                    f = self.features(x).flatten(1)
                return F.normalize(self.proj(f), dim=1)

        self.net = _Net()
        wpath = Path(weights)
        if not wpath.exists():
            raise FileNotFoundError(
                f"嵌入骨干不存在: {wpath}。先跑 scripts/embed_train.py 训练。")
        sd = torch.load(wpath, map_location="cpu")
        # strict=False：训练存档含 arc_weight（分类用），推理只需 features+proj
        self.net.load_state_dict(sd["state_dict"], strict=False)
        self.net.eval()
        self._mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def embed(self, crop_or_detection) -> np.ndarray:
        import cv2
        from PIL import Image
        crop_bgr = getattr(crop_or_detection, "crop", crop_or_detection)
        pil = Image.fromarray(crop_bgr[:, :, ::-1]).resize((224, 224))
        arr = self._np.array(pil).astype(self._np.float32) / 255.0
        t = (self._torch.from_numpy(arr).permute(2, 0, 1) - self._mean) / self._std
        with self._torch.no_grad():
            v = self.net.embed(t.unsqueeze(0)).squeeze(0).float().numpy()
        n = np.linalg.norm(v)
        return (v / n).astype(np.float32) if n > 0 else v.astype(np.float32)

    def embed_batch(self, crops):
        return np.stack([self.embed(c) for c in crops])


def make_embedder():
    """工厂：优先新 TurtleEmbedder（骨干存在时），否则回退 CarapaceEmbedder。"""
    if EMBED_BACKBONE_PATH.exists():
        try:
            return TurtleEmbedder()
        except Exception as e:
            print(f"warn: TurtleEmbedder 加载失败({e})，回退 CLIP")
    return CarapaceEmbedder()

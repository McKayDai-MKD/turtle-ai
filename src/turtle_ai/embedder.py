# src/turtle_ai/embedder.py
"""CLIP carapace embedder. Returns L2-normalized 512-d vectors."""
import numpy as np

from .config import EMBED_MODEL, EMBED_PRETRAINED


class CarapaceEmbedder:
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

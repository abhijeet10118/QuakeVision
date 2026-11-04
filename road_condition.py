import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

import cv2, numpy as np, torch
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.encoders import get_preprocessing_fn
from skimage.morphology import skeletonize

CELL = 48          # road is judged in 48x48 px stretches
BUF = 6            # px either side of the centreline that count as "road surface"

before = cv2.cvtColor(cv2.imread("before.png"), cv2.COLOR_BGR2RGB)
after  = cv2.cvtColor(cv2.imread("after.png"),  cv2.COLOR_BGR2RGB)
H, W = before.shape[:2]
ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
prep = get_preprocessing_fn("resnet34", pretrained="imagenet")

model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
model.load_state_dict(torch.load("road_unet.pth", map_location="cpu")); model.eval()
x = prep(cv2.copyMakeBorder(before, 0, ph, 0, pw, cv2.BORDER_REFLECT))
x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float()
with torch.no_grad():
    mb = (torch.sigmoid(model(x))[0, 0].numpy()[:H, :W] > 0.5).astype(np.uint8)

def match(src, ref):
    out = src.astype(np.float32)
    for c in range(3):
        s, r = src[..., c], ref[..., c]
        out[..., c] = (s - s.mean()) / (s.std() + 1e-6) * r.std() + r.mean()
    return np.clip(out, 0, 255).astype(np.uint8)

def ssim_map(a, b, sigma=3):
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    G = lambda z: cv2.GaussianBlur(z, (0, 0), sigma)
    ma, mb_ = G(a), G(b)
    va, vb, cov = G(a * a) - ma * ma, G(b * b) - mb_ * mb_, G(a * b) - ma * mb_
    return ((2 * ma * mb_ + C1) * (2 * cov + C2)) / ((ma**2 + mb_**2 + C1) * (va + vb + C2))

gb = cv2.cvtColor(before, cv2.COLOR_RGB2GRAY).astype(np.float32)
ga = cv2.cvtColor(match(after, before), cv2.COLOR_RGB2GRAY).astype(np.float32)
change = 1 - ssim_map(gb, ga)

skel = skeletonize(mb > 0).astype(np.uint8)
buf = cv2.dilate(skel, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*BUF+1, 2*BUF+1))) > 0

cells = []
for y0 in range(0, H, CELL):
    for x0 in range(0, W, CELL):
        s = skel[y0:y0+CELL, x0:x0+CELL]
        if s.sum() < 15:
            continue
        b = buf[y0:y0+CELL, x0:x0+CELL]
        cells.append((y0, x0, float(np.median(change[y0:y0+CELL, x0:x0+CELL][b]))))

vals = np.array([c[2] for c in cells])
zs = (vals - vals.mean()) / (vals.std() + 1e-9)
print("road stretches scored:", len(cells))
print("change percentiles 10/25/50/75/90:", np.round(np.percentile(vals, [10, 25, 50, 75, 90]), 3))

overlay = np.zeros_like(after)
for (y0, x0, v), z in zip(cells, zs):
    col = (0, 200, 0) if z < 0.5 else (255, 160, 0) if z < 1.5 else (255, 0, 0)
    sub = skel[y0:y0+CELL, x0:x0+CELL] > 0
    overlay[y0:y0+CELL, x0:x0+CELL][sub] = col
overlay = cv2.dilate(overlay, np.ones((3, 3), np.uint8))
canvas = after.copy()
canvas[overlay.any(axis=2)] = overlay[overlay.any(axis=2)]
cv2.imwrite("road_condition.png", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
print("saved road_condition.png (green = little change, orange = changed, red = most changed)")
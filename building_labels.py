import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

import cv2, numpy as np, torch, csv
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.encoders import get_preprocessing_fn

T1, T2 = 20, 33          # intact < T1 <= damaged < T2 <= destroyed

before = cv2.cvtColor(cv2.imread("before.png"), cv2.COLOR_BGR2RGB)
after  = cv2.cvtColor(cv2.imread("after.png"),  cv2.COLOR_BGR2RGB)
H, W = before.shape[:2]

model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
model.load_state_dict(torch.load("building_unet.pth", map_location="cpu")); model.eval()
prep = get_preprocessing_fn("resnet34", pretrained="imagenet")
ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
x = prep(cv2.copyMakeBorder(before, 0, ph, 0, pw, cv2.BORDER_REFLECT))
x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float()
with torch.no_grad():
    mask = (torch.sigmoid(model(x))[0, 0].numpy()[:H, :W] > 0.5).astype(np.uint8)

def match(src, ref):
    out = src.astype(np.float32)
    for c in range(3):
        s, r = src[..., c], ref[..., c]
        out[..., c] = (s - s.mean()) / (s.std() + 1e-6) * r.std() + r.mean()
    return np.clip(out, 0, 255).astype(np.uint8)

def texture(img):
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (3, 3), 0).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    return cv2.GaussianBlur(np.sqrt(gx**2 + gy**2), (0, 0), 6)

change = texture(match(after, before)) - texture(before)

n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
colors = {"intact": (0, 200, 0), "damaged": (255, 160, 0), "destroyed": (255, 0, 0)}
canvas = after.copy()
counts = {"large": {k: 0 for k in colors}, "small": {k: 0 for k in colors}}
rows = []
for i in range(1, n):
    area = int(stats[i, cv2.CC_STAT_AREA])
    if area < 200:
        continue
    sc = float(change[labels == i].mean())
    lab = "intact" if sc < T1 else "damaged" if sc < T2 else "destroyed"
    size = "large" if area > 3000 else "small"
    counts[size][lab] += 1
    rows.append((i, area, round(sc, 1), lab, size))
    cnts, _ = cv2.findContours((labels == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, cnts, -1, colors[lab], 3 if size == "large" else 1)

print("large buildings (>3000 px):", counts["large"])
print("small buildings (<=3000 px):", counts["small"])
cv2.imwrite("building_labels.png", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
with open("building_labels.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["id", "area_px", "score", "label", "size"]); w.writerows(rows)
print("saved building_labels.png and building_labels.csv")
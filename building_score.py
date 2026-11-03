import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

import cv2, numpy as np, torch, csv
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.encoders import get_preprocessing_fn

before = cv2.cvtColor(cv2.imread("before.png"), cv2.COLOR_BGR2RGB)
after  = cv2.cvtColor(cv2.imread("after.png"),  cv2.COLOR_BGR2RGB)
H, W = before.shape[:2]

# footprints from the BEFORE image
model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
model.load_state_dict(torch.load("building_unet.pth", map_location="cpu"))
model.eval()
prep = get_preprocessing_fn("resnet34", pretrained="imagenet")
ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
x = prep(cv2.copyMakeBorder(before, 0, ph, 0, pw, cv2.BORDER_REFLECT))
x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float()
with torch.no_grad():
    mask = (torch.sigmoid(model(x))[0, 0].numpy()[:H, :W] > 0.5).astype(np.uint8)

# same colour matching and texture change as before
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

# one score per building (connected blob in the mask), skipping tiny blobs
n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
rows = []
for i in range(1, n):
    area = int(stats[i, cv2.CC_STAT_AREA])
    if area < 200:
        continue
    rows.append((i, area, float(change[labels == i].mean())))

scores = np.array([r[2] for r in rows])
print("buildings scored:", len(rows))
print("score percentiles 10/25/50/75/90:", np.round(np.percentile(scores, [10, 25, 50, 75, 90]), 1))

# outlines on the AFTER image: green = lowest third, yellow = middle, red = highest third
lo, hi = np.percentile(scores, [33, 66])
canvas = after.copy()
for i, area, sc in rows:
    color = (0, 200, 0) if sc < lo else (255, 200, 0) if sc < hi else (255, 0, 0)
    cnts, _ = cv2.findContours((labels == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, cnts, -1, color, 2)
cv2.imwrite("building_scores.png", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))

with open("building_scores.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "area_px", "texture_change"])
    w.writerows(rows)
print("saved building_scores.png and building_scores.csv")
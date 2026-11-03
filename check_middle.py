import os
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
import cv2, numpy as np, csv

before = cv2.imread("before.png")
after  = cv2.imread("after.png")

rows = list(csv.DictReader(open("building_scores.csv")))
rows = [r for r in rows if int(r["area_px"]) > 3000]
rows = [r for r in rows if 20 <= float(r["texture_change"]) <= 60]
rows.sort(key=lambda r: float(r["texture_change"]))
step = max(1, len(rows) // 8)
picks = rows[::step][:8]

# need the same labels as before: rebuild them from the saved outline image is not possible,
# so we locate each building by re-running the mask
import torch
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.encoders import get_preprocessing_fn
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
rgb = cv2.cvtColor(before, cv2.COLOR_BGR2RGB)
H, W = rgb.shape[:2]
model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
model.load_state_dict(torch.load("building_unet.pth", map_location="cpu")); model.eval()
prep = get_preprocessing_fn("resnet34", pretrained="imagenet")
ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
x = prep(cv2.copyMakeBorder(rgb, 0, ph, 0, pw, cv2.BORDER_REFLECT))
x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float()
with torch.no_grad():
    mask = (torch.sigmoid(model(x))[0, 0].numpy()[:H, :W] > 0.5).astype(np.uint8)
n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

tiles = []
for r in picks:
    i = int(r["id"])
    x0, y0 = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
    w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
    pad = 20
    ys, ye = max(0, y0 - pad), min(H, y0 + h + pad)
    xs, xe = max(0, x0 - pad), min(W, x0 + w + pad)
    b = cv2.resize(before[ys:ye, xs:xe], (200, 200))
    a = cv2.resize(after[ys:ye, xs:xe], (200, 200))
    t = np.vstack([b, a])
    cv2.putText(t, "id %d: %.0f" % (i, float(r["texture_change"])), (5, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    tiles.append(t)

cv2.imwrite("check_middle.png", np.hstack(tiles))
print("saved check_middle.png (left 4 = lowest scores, right 4 = highest)")
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

import cv2, numpy as np, torch, csv
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.encoders import get_preprocessing_fn

before = cv2.cvtColor(cv2.imread("before.png"), cv2.COLOR_BGR2RGB)
H, W = before.shape[:2]
model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
model.load_state_dict(torch.load("building_unet.pth", map_location="cpu")); model.eval()
prep = get_preprocessing_fn("resnet34", pretrained="imagenet")
ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
x = prep(cv2.copyMakeBorder(before, 0, ph, 0, pw, cv2.BORDER_REFLECT))
x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float()
with torch.no_grad():
    mask = (torch.sigmoid(model(x))[0, 0].numpy()[:H, :W] > 0.5).astype(np.uint8)
n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

sol = {}
for i in range(1, n):
    cnts, _ = cv2.findContours((labels == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.contourArea(cv2.convexHull(c))
    sol[i] = cv2.contourArea(c) / hull if hull > 0 else 0

rows = list(csv.DictReader(open("damage_buildings.csv")))
vals = np.array([sol[int(r["id"])] for r in rows])
print("solidity percentiles 10/25/50/75/90:", np.round(np.percentile(vals, [10, 25, 50, 75, 90]), 2))

rows.sort(key=lambda r: sol[int(r["id"])])
picks = rows[:4] + rows[-4:]          # 4 lowest solidity, 4 highest
tiles = []
for r in picks:
    i = int(r["id"])
    x0, y0 = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
    w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
    pad = 30
    ys, ye = max(0, y0 - pad), min(H, y0 + h + pad)
    xs, xe = max(0, x0 - pad), min(W, x0 + w + pad)
    b = cv2.resize(before[ys:ye, xs:xe], (200, 200))
    m = cv2.resize((labels[ys:ye, xs:xe] == i).astype(np.uint8), (200, 200), interpolation=cv2.INTER_NEAREST)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(b, cnts, -1, (255, 255, 0), 1)
    cv2.putText(b, "id %d sol %.2f" % (i, sol[i]), (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    tiles.append(b)
cv2.imwrite("check_shape.png", cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR))
print("saved check_shape.png (left 4 = lowest solidity, right 4 = highest)")
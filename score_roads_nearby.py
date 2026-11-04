import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

import cv2, numpy as np, torch, csv
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.encoders import get_preprocessing_fn
from skimage.morphology import skeletonize

CELL = 48
RADII = (15, 30, 60)
before = cv2.cvtColor(cv2.imread("before.png"), cv2.COLOR_BGR2RGB)
after  = cv2.cvtColor(cv2.imread("after.png"),  cv2.COLOR_BGR2RGB)
H, W = before.shape[:2]
ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
prep = get_preprocessing_fn("resnet34", pretrained="imagenet")

def run(path, img):
    m = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
    m.load_state_dict(torch.load(path, map_location="cpu")); m.eval()
    x = prep(cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT))
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float()
    with torch.no_grad():
        return (torch.sigmoid(m(x))[0, 0].numpy()[:H, :W] > 0.5).astype(np.uint8)

bmask = run("building_unet.pth", before)
mb = run("road_unet.pth", before)
ma = run("road_unet.pth", after)
skel = skeletonize(mb > 0).astype(np.uint8)
ma_d = cv2.dilate(ma, np.ones((9, 9), np.uint8))

# building masks by label, using the ids and labels in damage_buildings.csv
n, labels, stats, _ = cv2.connectedComponentsWithStats(bmask, connectivity=8)
lab_of = {int(r["id"]): r["label"] for r in csv.DictReader(open("damage_buildings.csv"))}
w_img = np.zeros(labels.shape, np.float32)       # weighted: destroyed 1, damaged 0.5
d_img = np.zeros(labels.shape, np.float32)       # destroyed only
for i, lab in lab_of.items():
    if lab == "destroyed":
        w_img[labels == i] = 1.0; d_img[labels == i] = 1.0
    elif lab == "damaged":
        w_img[labels == i] = 0.5

order = ["clear", "partial", "blocked"]
mine = {(int(r["y0"]), int(r["x0"])): r["my_label"] for r in csv.DictReader(open("my_road_labels.csv"))}

def nearby(img, y0, x0, R):
    ys, xs = max(0, y0 - R), max(0, x0 - R)
    ye, xe = min(H, y0 + CELL + R), min(W, x0 + CELL + R)
    s = np.zeros((ye - ys, xe - xs), np.uint8)
    s[y0 - ys:y0 - ys + CELL, x0 - xs:x0 - xs + CELL] = skel[y0:y0+CELL, x0:x0+CELL]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*R+1, 2*R+1))
    area = cv2.dilate(s, k) > 0
    return float(img[ys:ye, xs:xe][area].mean())

feats = {"lost road (1 - kept)": [], **{"destroyed bldgs within %d px" % R: [] for R in RADII},
         **{"weighted bldgs within %d px" % R: [] for R in RADII}}
y = []
for (y0, x0), lab in mine.items():
    if lab not in order:
        continue
    s = skel[y0:y0+CELL, x0:x0+CELL] > 0
    if s.sum() < 15:
        print("cell not on the grid, skipped:", y0, x0); continue
    y.append(order.index(lab))
    feats["lost road (1 - kept)"].append(1 - float(ma_d[y0:y0+CELL, x0:x0+CELL][s].mean()))
    for R in RADII:
        feats["destroyed bldgs within %d px" % R].append(nearby(d_img, y0, x0, R))
        feats["weighted bldgs within %d px" % R].append(nearby(w_img, y0, x0, R))
y = np.array(y)
feats = {k: np.array(v) for k, v in feats.items()}
print("stretches compared:", len(y), " clear/partial/blocked:", [int((y == k).sum()) for k in range(3)])

def ranks(a): return np.argsort(np.argsort(a)).astype(float)
def auc(score, pos):
    p, q = score[pos], score[~pos]
    if len(p) == 0 or len(q) == 0: return float("nan")
    return np.mean([(a > b) + 0.5 * (a == b) for a in p for b in q])
def z(a): return (a - a.mean()) / (a.std() + 1e-9)

best_b = max((k for k in feats if "weighted" in k), key=lambda k: np.corrcoef(ranks(feats[k]), ranks(y))[0, 1])
feats["lost road + " + best_b] = (z(feats["lost road (1 - kept)"]) + z(feats[best_b])) / 2

print("\n%-44s rank-corr  AUC blocked  AUC partial-or-worse" % "signal")
for k, v in feats.items():
    rho = np.corrcoef(ranks(v), ranks(y))[0, 1]
    print("%-44s %8.2f %11.2f %17.2f" % (k, rho, auc(v, y == 2), auc(v, y >= 1)))

print("\nmean of '%s' by your label:" % best_b)
for k in range(3):
    s = feats[best_b][y == k]
    print("  %-8s n=%2d  mean %.2f  range %.2f to %.2f" % (order[k], len(s), s.mean(), s.min(), s.max()))
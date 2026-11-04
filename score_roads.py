import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

import cv2, numpy as np, torch, csv, itertools
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.encoders import get_preprocessing_fn
from skimage.morphology import skeletonize

CELL, BUF = 48, 6
before = cv2.cvtColor(cv2.imread("before.png"), cv2.COLOR_BGR2RGB)
after  = cv2.cvtColor(cv2.imread("after.png"),  cv2.COLOR_BGR2RGB)
H, W = before.shape[:2]
ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
prep = get_preprocessing_fn("resnet34", pretrained="imagenet")

model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
model.load_state_dict(torch.load("road_unet.pth", map_location="cpu")); model.eval()

def roads(img):
    x = prep(cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT))
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float()
    with torch.no_grad():
        return (torch.sigmoid(model(x))[0, 0].numpy()[:H, :W] > 0.5).astype(np.uint8)

mb, ma = roads(before), roads(after)

def match(src, ref):
    out = src.astype(np.float32)
    for c in range(3):
        s, r = src[..., c], ref[..., c]
        out[..., c] = (s - s.mean()) / (s.std() + 1e-6) * r.std() + r.mean()
    return np.clip(out, 0, 255).astype(np.uint8)

def ssim_map(a, b, sigma=3):
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    G = lambda z: cv2.GaussianBlur(z, (0, 0), sigma)
    m1, m2 = G(a), G(b)
    va, vb, cov = G(a * a) - m1 * m1, G(b * b) - m2 * m2, G(a * b) - m1 * m2
    return ((2 * m1 * m2 + C1) * (2 * cov + C2)) / ((m1**2 + m2**2 + C1) * (va + vb + C2))

gb = cv2.cvtColor(before, cv2.COLOR_RGB2GRAY).astype(np.float32)
ga = cv2.cvtColor(match(after, before), cv2.COLOR_RGB2GRAY).astype(np.float32)
change = 1 - ssim_map(gb, ga)

skel = skeletonize(mb > 0).astype(np.uint8)
buf = cv2.dilate(skel, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*BUF+1, 2*BUF+1))) > 0
# road still detected in the after image, near this stretch (a "road kept" fraction)
ma_d = cv2.dilate(ma, np.ones((9, 9), np.uint8))

order = ["clear", "partial", "blocked"]
mine = {(int(r["y0"]), int(r["x0"])): r["my_label"] for r in csv.DictReader(open("my_road_labels.csv"))}

keys, ssim_v, kept_v = [], [], []
for (y0, x0), lab in mine.items():
    if lab not in order:
        continue
    s = skel[y0:y0+CELL, x0:x0+CELL] > 0
    b = buf[y0:y0+CELL, x0:x0+CELL]
    if s.sum() < 15:
        print("cell not on the grid, skipped:", y0, x0); continue
    keys.append(lab)
    ssim_v.append(float(np.median(change[y0:y0+CELL, x0:x0+CELL][b])))
    kept_v.append(float(ma_d[y0:y0+CELL, x0:x0+CELL][s].mean()))   # 1 = skeleton fully re-detected after

y = np.array([order.index(k) for k in keys])
ssim_v, kept_v = np.array(ssim_v), np.array(kept_v)
print("stretches compared:", len(y), " clear/partial/blocked:", [int((y == k).sum()) for k in range(3)])

def ranks(a): return np.argsort(np.argsort(a)).astype(float)
def auc(score, pos):
    p, q = score[pos], score[~pos]
    if len(p) == 0 or len(q) == 0: return float("nan")
    return np.mean([(a > b) + 0.5 * (a == b) for a in p for b in q])
def z(a): return (a - a.mean()) / (a.std() + 1e-9)

sig = {"SSIM change": ssim_v, "road lost after (1 - kept)": 1 - kept_v,
       "SSIM + road lost": (z(ssim_v) + z(1 - kept_v)) / 2}
print("\n%-28s rank-corr  AUC blocked  AUC partial-or-worse" % "signal")
for name, v in sig.items():
    rho = np.corrcoef(ranks(v), ranks(y))[0, 1]
    print("%-28s %8.2f %11.2f %17.2f" % (name, rho, auc(v, y == 2), auc(v, y >= 1)))

print("\nmean SSIM change by your label:")
for k in range(3):
    s = ssim_v[y == k]
    print("  %-8s n=%2d  mean %.3f  range %.3f to %.3f" % (order[k], len(s), s.mean(), s.min(), s.max()))

v = sig["SSIM change"]
cand = np.unique(np.round(np.percentile(v, range(5, 96, 5)), 3))
best = []
for t1, t2 in itertools.combinations(cand, 2):
    pred = np.where(v < t1, 0, np.where(v < t2, 1, 2))
    best.append((np.mean(pred == y), t1, t2))
best.sort(reverse=True)
print("\nbest cutoffs for SSIM change (fitted to your 40, so optimistic):")
for a, t1, t2 in best[:5]:
    print("  T1=%.3f T2=%.3f accuracy %.0f%%" % (t1, t2, 100 * a))
a, t1, t2 = best[0]
pred = np.where(v < t1, 0, np.where(v < t2, 1, 2))
print("\nconfusion (rows = you, columns = method):  clear partial blocked")
for k in range(3):
    print("  %-8s" % order[k], [int(np.sum((y == k) & (pred == q))) for q in range(3)])
print("within one level: %.0f%%" % (100 * np.mean(np.abs(pred - y) <= 1)))
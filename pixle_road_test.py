import os
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
import cv2, numpy as np, csv

CELL = 48
before = cv2.cvtColor(cv2.imread("before.png"), cv2.COLOR_BGR2RGB)
after  = cv2.cvtColor(cv2.imread("after.png"),  cv2.COLOR_BGR2RGB)

def match(src, ref):
    out = src.astype(np.float32)
    for c in range(3):
        s, r = src[..., c], ref[..., c]
        out[..., c] = (s - s.mean()) / (s.std() + 1e-6) * r.std() + r.mean()
    return np.clip(out, 0, 255).astype(np.uint8)

after = match(after, before)

def feats(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (3, 3), 0).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    tex = cv2.GaussianBlur(np.sqrt(gx**2 + gy**2), (0, 0), 2)
    return hsv[..., 1].astype(np.float32), hsv[..., 2].astype(np.float32), tex, g

Sb, Vb, Tb, Gb = feats(before)
Sa, Va, Ta, Ga = feats(after)

# asphalt rule (pixels only): low colour, mid brightness, smooth
asph_b = (Sb < 60) & (Vb > 50) & (Vb < 170) & (Tb < 25)
asph_a = (Sa < 60) & (Va > 50) & (Va < 170) & (Ta < 25)

order = ["clear", "partial", "blocked"]
mine = {(int(r["y0"]), int(r["x0"])): r["my_label"] for r in csv.DictReader(open("my_road_labels.csv"))}

rows = []
for (y0, x0), lab in mine.items():
    if lab not in order:
        continue
    sl = (slice(y0, y0 + CELL), slice(x0, x0 + CELL))
    m = asph_b[sl]
    if m.sum() < 150:
        print("too little asphalt in cell, skipped:", y0, x0, lab); continue
    lost = 1 - asph_a[sl][m].mean()                    # share of road pixels no longer asphalt-like
    tex  = float((Ta[sl] - Tb[sl])[m].mean())          # roughness increase on road pixels
    sat  = float((Sa[sl] - Sb[sl])[m].mean())          # colour (tan/brown) increase
    rows.append((order.index(lab), lost, tex, sat))

y = np.array([r[0] for r in rows])
print("cells compared:", len(y), " clear/partial/blocked:", [int((y == k).sum()) for k in range(3)])

def ranks(a): return np.argsort(np.argsort(a)).astype(float)
def auc(s, pos):
    p, q = s[pos], s[~pos]
    if len(p) == 0 or len(q) == 0: return float("nan")
    return np.mean([(a > b) + 0.5 * (a == b) for a in p for b in q])
def z(a): return (a - a.mean()) / (a.std() + 1e-9)

sig = {"asphalt lost": np.array([r[1] for r in rows]),
       "roughness increase": np.array([r[2] for r in rows]),
       "colour increase": np.array([r[3] for r in rows])}
sig["all three"] = (z(sig["asphalt lost"]) + z(sig["roughness increase"]) + z(sig["colour increase"])) / 3

print("\n%-20s rank-corr  AUC blocked  AUC partial-or-worse" % "signal")
for k, v in sig.items():
    print("%-20s %8.2f %11.2f %17.2f" % (k, np.corrcoef(ranks(v), ranks(y))[0, 1], auc(v, y == 2), auc(v, y >= 1)))
print("\nmean 'asphalt lost' by your label:")
for k in range(3):
    s = sig["asphalt lost"][y == k]
    print("  %-8s n=%2d  mean %.2f" % (order[k], len(s), s.mean()))
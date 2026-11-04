import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

import cv2, numpy as np, torch, csv
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.encoders import get_preprocessing_fn

# new score = average of z-scored texture change and z-scored SSIM change
T1, T2 = -0.75, 0.0        # intact < T1 <= damaged < T2 <= destroyed (starting point, see notes)
OLD_T1, OLD_T2 = 20, 33    # old texture-only cutoffs, kept for comparison
MIN_BLDG = 600             # ignore tiny blobs and slivers
LARGE = 3000               # "large" building threshold (px)
SOLID = 0.80               # only recorded in the CSV, not used for counting
MIN_ROAD_SEG = 150         # drop lost-road specks smaller than this
NEAR = 25                  # px distance for "near a lost road"

before = cv2.cvtColor(cv2.imread("before.png"), cv2.COLOR_BGR2RGB)
after  = cv2.cvtColor(cv2.imread("after.png"),  cv2.COLOR_BGR2RGB)
H, W = before.shape[:2]
ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
prep = get_preprocessing_fn("resnet34", pretrained="imagenet")

def load(path):
    m = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
    m.load_state_dict(torch.load(path, map_location="cpu")); m.eval()
    return m

def predict(model, img):
    x = prep(cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT))
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float()
    with torch.no_grad():
        return torch.sigmoid(model(x))[0, 0].numpy()[:H, :W]

# ---------- change signals ----------
bmask = (predict(load("building_unet.pth"), before) > 0.5).astype(np.uint8)

def match(src, ref):
    out = src.astype(np.float32)
    for c in range(3):
        s, r = src[..., c], ref[..., c]
        out[..., c] = (s - s.mean()) / (s.std() + 1e-6) * r.std() + r.mean()
    return np.clip(out, 0, 255).astype(np.uint8)

after_m = match(after, before)
gb = cv2.cvtColor(before,  cv2.COLOR_RGB2GRAY).astype(np.float32)
ga = cv2.cvtColor(after_m, cv2.COLOR_RGB2GRAY).astype(np.float32)

def texture(g8):
    g = cv2.GaussianBlur(g8, (3, 3), 0).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    return cv2.GaussianBlur(np.sqrt(gx**2 + gy**2), (0, 0), 6)

def ssim_map(a, b, sigma=3):
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    G = lambda z: cv2.GaussianBlur(z, (0, 0), sigma)
    ma, mb = G(a), G(b)
    va, vb, cov = G(a * a) - ma * ma, G(b * b) - mb * mb, G(a * b) - ma * mb
    return ((2 * ma * mb + C1) * (2 * cov + C2)) / ((ma**2 + mb**2 + C1) * (va + vb + C2))

tex_change  = texture(ga.astype(np.uint8)) - texture(gb.astype(np.uint8))
ssim_change = 1 - ssim_map(gb, ga)

# ---------- roads ----------
rmodel = load("road_unet.pth")
mb = (predict(rmodel, before) > 0.5).astype(np.uint8)
ma = (predict(rmodel, after)  > 0.5).astype(np.uint8)
lost = ((mb == 1) & (cv2.dilate(ma, np.ones((9, 9), np.uint8)) == 0)).astype(np.uint8)

nl, ll, ls, _ = cv2.connectedComponentsWithStats(lost, connectivity=8)
lost_clean = np.zeros_like(lost)
n_segments = 0
for j in range(1, nl):
    if ls[j, cv2.CC_STAT_AREA] >= MIN_ROAD_SEG:
        lost_clean[ll == j] = 1
        n_segments += 1
near_lost = cv2.dilate(lost_clean, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*NEAR+1, 2*NEAR+1)))

# ---------- pass 1: measure every building ----------
n, labels, stats, _ = cv2.connectedComponentsWithStats(bmask, connectivity=8)
info = []
for i in range(1, n):
    area = int(stats[i, cv2.CC_STAT_AREA])
    if area < MIN_BLDG:
        continue
    sel = labels == i
    cnts, _ = cv2.findContours(sel.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.contourArea(cv2.convexHull(c))
    sol = cv2.contourArea(c) / hull if hull > 0 else 0
    info.append(dict(id=i, area=area, sel=sel, cnts=cnts, sol=sol,
                     tex=float(tex_change[sel].mean()),
                     ssim=float(ssim_change[sel].mean()),
                     near=bool(near_lost[sel].any())))

def z(a): return (a - a.mean()) / (a.std() + 1e-9)
tex_arr  = np.array([b["tex"]  for b in info])
ssim_arr = np.array([b["ssim"] for b in info])
score = (z(tex_arr) + z(ssim_arr)) / 2          # z-scored over ALL buildings in this image

# ---------- pass 2: labels, drawing, CSV ----------
colors = {"intact": (0, 200, 0), "damaged": (255, 160, 0), "destroyed": (255, 255, 0)}
canvas = after.copy()
canvas[lost_clean > 0] = [255, 0, 0]

rows = []
for b, sc in zip(info, score):
    lab     = "intact" if sc < T1 else "damaged" if sc < T2 else "destroyed"
    old_lab = "intact" if b["tex"] < OLD_T1 else "damaged" if b["tex"] < OLD_T2 else "destroyed"
    size = "large" if b["area"] > LARGE else "small"
    rows.append((b["id"], b["area"], round(float(sc), 2), lab, size, b["near"],
                 round(b["sol"], 2), b["sol"] >= SOLID,
                 round(b["tex"], 1), round(b["ssim"], 3), old_lab))
    cv2.drawContours(canvas, b["cnts"], -1, colors[lab], 3 if size == "large" else 1)

legend = list(colors.items()) + [("lost road", (255, 0, 0))]
for k, (name, c) in enumerate(legend):
    cv2.rectangle(canvas, (10, 10 + 28*k), (30, 30 + 28*k), c, -1)
    cv2.putText(canvas, name, (38, 27 + 28*k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

cv2.imwrite("combined_damage.png", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
with open("damage_buildings.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "area_px", "score", "label", "size", "near_lost_road",
                "solidity", "clean_shape", "texture_change", "ssim_change", "old_label"])
    w.writerows(rows)

# ---------- summary ----------
order = ["intact", "damaged", "destroyed"]

def tally(size, idx):
    sub = [r for r in rows if r[4] == size]
    return {k: sum(1 for r in sub if r[idx] == k) for k in order}, len(sub)

lines = []
for size, title in (("large", "Large buildings (>%d px)" % LARGE),
                    ("small", "Small buildings (<=%d px, less reliable)" % LARGE)):
    t, tot = tally(size, 3)
    o, _ = tally(size, 10)
    lines.append("%s: %d total      new score (old texture-only in brackets)" % (title, tot))
    for k in order:
        lines.append("  %-9s %3d  (%.0f%%)    [%d]" % (k, t[k], 100 * t[k] / max(tot, 1), o[k]))

nd = sum(1 for r in rows if r[3] == "destroyed")
nd_near = sum(1 for r in rows if r[3] == "destroyed" and r[5])
lines.append("")
lines.append("Roads: share before %.2f%%, after %.2f%%" % (100 * mb.mean(), 100 * ma.mean()))
lines.append("Share of before-roads lost (after speck filter): %.1f%%" % (100 * lost_clean.sum() / max(mb.sum(), 1)))
lines.append("Lost-road segments (>= %d px): %d" % (MIN_ROAD_SEG, n_segments))
lines.append("Destroyed buildings within %d px of a lost road: %d of %d" % (NEAR, nd_near, nd))

# check against your hand labels, if the file is there
if os.path.exists("my_labels.csv"):
    mine = {int(r["id"]): r["my_label"] for r in csv.DictReader(open("my_labels.csv"))}
    cmp_rows = [(mine[r[0]], r[3]) for r in rows if r[0] in mine and mine[r[0]] in order]
    if cmp_rows:
        acc = np.mean([m == p for m, p in cmp_rows])
        off1 = np.mean([abs(order.index(m) - order.index(p)) <= 1 for m, p in cmp_rows])
        lines.append("")
        lines.append("Against your %d hand labels: exact %.0f%%, within one level %.0f%%" % (len(cmp_rows), 100 * acc, 100 * off1))
        lines.append("  rows = you, columns = method:   intact damaged destroyed")
        for m in order:
            cnt = [sum(1 for a, p in cmp_rows if a == m and p == q) for q in order]
            lines.append("  %-10s %7d %7d %9d" % (m, *cnt))

lines.append("")
lines.append("Caveats: score = average of z-scored texture and SSIM change; cutoffs (%.2f, %.2f) were chosen" % (T1, T2))
lines.append("from 40 hand labels by one person, so expect roughly 70-75%% exact agreement on new buildings;")
lines.append("tree-covered buildings are missed, merged blobs get one label; lost roads mean 'needs checking'.")
text = "\n".join(lines)
print(text)
open("damage_summary.txt", "w").write(text)
print("\nsaved combined_damage.png, damage_buildings.csv, damage_summary.txt")
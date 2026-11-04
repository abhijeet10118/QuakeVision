import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

import cv2, numpy as np, torch, csv
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.encoders import get_preprocessing_fn

before = cv2.cvtColor(cv2.imread("before.png"), cv2.COLOR_BGR2RGB)
after  = cv2.cvtColor(cv2.imread("after.png"),  cv2.COLOR_BGR2RGB)
H, W = before.shape[:2]

# same blobs and ids as before
model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
model.load_state_dict(torch.load("building_unet.pth", map_location="cpu")); model.eval()
prep = get_preprocessing_fn("resnet34", pretrained="imagenet")
ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
x = prep(cv2.copyMakeBorder(before, 0, ph, 0, pw, cv2.BORDER_REFLECT))
x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float()
with torch.no_grad():
    mask = (torch.sigmoid(model(x))[0, 0].numpy()[:H, :W] > 0.5).astype(np.uint8)
n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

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

# one full-image map per signal (higher = more change)
maps = {
    "texture (current)": texture(ga.astype(np.uint8)) - texture(gb.astype(np.uint8)),
    "colour change":     cv2.GaussianBlur(np.abs(after_m.astype(np.float32) - before.astype(np.float32)).mean(axis=2), (0, 0), 3),
    "SSIM change":       1 - ssim_map(gb, ga),
    "brightness (signed)": cv2.GaussianBlur(ga - gb, (0, 0), 3),
}

order = ["intact", "damaged", "destroyed"]
mine = {int(r["id"]): r["my_label"] for r in csv.DictReader(open("my_labels.csv"))}
ids = [i for i in mine if mine[i] in order]
y = np.array([order.index(mine[i]) for i in ids])
print("buildings compared:", len(ids))

def blob_mean(m, i):
    x0, y0 = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
    w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
    sel = labels[y0:y0+h, x0:x0+w] == i
    return float(m[y0:y0+h, x0:x0+w][sel].mean())

feat = {k: np.array([blob_mean(m, i) for i in ids]) for k, m in maps.items()}

def z(a): return (a - a.mean()) / (a.std() + 1e-9)
t, c, s = z(feat["texture (current)"]), z(feat["colour change"]), z(feat["SSIM change"])
feat["texture + SSIM"] = (t + s) / 2
feat["texture + colour"] = (t + c) / 2
feat["texture + SSIM + colour"] = (t + s + c) / 3

def ranks(a): return np.argsort(np.argsort(a)).astype(float)
def auc(score, pos):
    p, q = score[pos], score[~pos]
    if len(p) == 0 or len(q) == 0: return float("nan")
    return np.mean([(a > b) + 0.5 * (a == b) for a in p for b in q])

rows = []
for name, v in feat.items():
    rho = np.corrcoef(ranks(v), ranks(y))[0, 1]
    rows.append((rho, auc(v, y == 2), auc(v, y >= 1), name))
rows.sort(reverse=True)

print("\n%-26s rank-corr  AUC destroyed  AUC damaged-or-worse" % "signal")
for rho, a1, a2, name in rows:
    print("%-26s %8.2f %13.2f %17.2f" % (name, rho, a1, a2))

print("\nhow similar the single signals are (rank correlation between them):")
names = ["texture (current)", "colour change", "SSIM change"]
for a in names:
    print("  %-18s" % a, " ".join("%5.2f" % np.corrcoef(ranks(feat[a]), ranks(feat[b]))[0, 1] for b in names))
    
# ---- cutoffs for texture + SSIM, plus confusion matrix ----
v = feat["texture + SSIM"]
cand = np.unique(np.round(v, 2))
best = []
for i1, t1 in enumerate(cand):
    for t2 in cand[i1 + 1:]:
        pred = np.where(v < t1, 0, np.where(v < t2, 1, 2))
        best.append((np.mean(pred == y), t1, t2))
best.sort(reverse=True)
print("\nbest cutoffs on z-scored texture+SSIM (fitted to your 40 labels, so optimistic):")
for a, t1, t2 in best[:5]:
    print("  T1=%.2f T2=%.2f accuracy %.0f%%" % (t1, t2, 100 * a))

a, t1, t2 = best[0]
pred = np.where(v < t1, 0, np.where(v < t2, 1, 2))
print("\nconfusion at the best cutoffs (rows = you, columns = method):  intact damaged destroyed")
for k, nm in enumerate(order):
    print("  %-10s" % nm, [int(np.sum((y == k) & (pred == q))) for q in range(3)])
print("\nwithin one level: %.0f%%" % (100 * np.mean(np.abs(pred - y) <= 1)))
print("ids 69 and 65:", [(i, round(float(v[ids.index(i)]), 2), order[pred[ids.index(i)]]) for i in (69, 65)])
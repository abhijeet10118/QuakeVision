import os, sys, time
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

import cv2, numpy as np, torch, csv
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.encoders import get_preprocessing_fn

CELL, WIN = 48, 192
S = int(sys.argv[1]) if len(sys.argv) > 1 else 2          # scale: python score_damage_model.py 2
torch.set_num_threads(os.cpu_count())

after = cv2.cvtColor(cv2.imread("after.png"), cv2.COLOR_BGR2RGB)
H, W = after.shape[:2]
model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=3)
model.load_state_dict(torch.load("road_damage_unet.pth", map_location="cpu")); model.eval()
prep = get_preprocessing_fn("resnet34", pretrained="imagenet")

order = ["clear", "partial", "blocked"]
mine = {(int(r["y0"]), int(r["x0"])): r["my_label"] for r in csv.DictReader(open("my_road_labels.csv"))}
cells = [(k, lab) for k, lab in mine.items() if lab in order]
y = np.array([order.index(lab) for _, lab in cells])
print("scale %dx | cells: %d | clear/partial/blocked: %s" % (S, len(cells), [int((y == k).sum()) for k in range(3)]))

def cell_probs(y0, x0):
    ys = int(min(max(0, y0 + CELL // 2 - WIN // 2), H - WIN))
    xs = int(min(max(0, x0 + CELL // 2 - WIN // 2), W - WIN))
    big = cv2.resize(after[ys:ys + WIN, xs:xs + WIN], None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
    x = torch.from_numpy(prep(big)).permute(2, 0, 1).unsqueeze(0).float()
    with torch.no_grad():
        p = torch.softmax(model(x), 1)[0].numpy()
    r0, r1 = (y0 - ys) * S, (min(y0 + CELL, H) - ys) * S
    c0, c1 = (x0 - xs) * S, (min(x0 + CELL, W) - xs) * S
    return p[1][r0:r1, c0:c1], p[2][r0:r1, c0:c1]

cache = "damage_scores_%dx.npz" % S
if os.path.exists(cache):
    d = np.load(cache); f = {k: d[k] for k in d.files}
    print("loaded cached results from", cache)
else:
    f = {"mean P(blocked)": [], "90th pct P(blocked)": [], "blocked share of road": []}
    t0 = time.time()
    for i, ((y0, x0), _) in enumerate(cells):
        pc, pb = cell_probs(y0, x0)
        f["mean P(blocked)"].append(pb.mean())
        f["90th pct P(blocked)"].append(np.percentile(pb, 90))
        f["blocked share of road"].append(pb.mean() / (pb.mean() + pc.mean() + 1e-6))
        if i == 0 or (i + 1) % 5 == 0:
            print("  cell %2d/%d done, %.0f s elapsed" % (i + 1, len(cells), time.time() - t0), flush=True)
    f = {k: np.array(v) for k, v in f.items()}
    np.savez(cache, **f)

def ranks(a): return np.argsort(np.argsort(a)).astype(float)
def auc(score, pos):
    p, q = score[pos], score[~pos]
    if len(p) == 0 or len(q) == 0: return float("nan")
    return np.mean([(a > b) + 0.5 * (a == b) for a in p for b in q])

print("\nscale  signal                      rank-corr  AUC blocked  AUC partial-or-worse")
for name, v in f.items():
    rho = np.corrcoef(ranks(v), ranks(y))[0, 1]
    print("%3dx   %-26s %8.2f %11.2f %17.2f" % (S, name, rho, auc(v, y == 2), auc(v, y >= 1)))
v = f["mean P(blocked)"]
print("\nmean P(blocked) by your label:")
for k in range(3):
    print("  %-8s n=%2d  mean %.3f  range %.3f to %.3f" % (order[k], (y == k).sum(), v[y == k].mean(), v[y == k].min(), v[y == k].max()))
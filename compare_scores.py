import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

import cv2, numpy as np, torch, csv, itertools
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

def texture(img, sigma):
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (3, 3), 0).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    return cv2.GaussianBlur(np.sqrt(gx**2 + gy**2), (0, 0), sigma)

after_m = match(after, before)
change = {s: texture(after_m, s) - texture(before, s) for s in (6, 3, 1.5)}

order = ["intact", "damaged", "destroyed"]
mine = {int(r["id"]): r["my_label"] for r in csv.DictReader(open("my_labels.csv"))}
ids = [i for i in mine if mine[i] in order]
y = np.array([order.index(mine[i]) for i in ids])
print("buildings compared:", len(ids))

def blob_values(i, sigma, erode):
    x0, y0 = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
    w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
    m = (labels[y0:y0+h, x0:x0+w] == i).astype(np.uint8)
    if erode > 0:
        er = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*erode+1, 2*erode+1)))
        if er.sum() >= 50:
            m = er
    return change[sigma][y0:y0+h, x0:x0+w][m > 0]

def ranks(a):
    return np.argsort(np.argsort(a)).astype(float)

results = []
for sigma, erode, stat in itertools.product((6, 3, 1.5), (0, 5, 10), ("mean", "median")):
    f = np.mean if stat == "mean" else np.median
    s = np.array([f(blob_values(i, sigma, erode)) for i in ids])
    rho = np.corrcoef(ranks(s), ranks(y))[0, 1]          # rank correlation with your labels
    cand = np.percentile(s, range(5, 96, 5))
    best = 0
    for t1, t2 in itertools.combinations(cand, 2):
        pred = np.where(s < t1, 0, np.where(s < t2, 1, 2))
        best = max(best, np.mean(pred == y))
    bestd = max(np.mean((s >= t) == (y == 2)) for t in cand)   # destroyed vs not
    results.append((rho, best, bestd, sigma, erode, stat))

results.sort(reverse=True)
print("\nsigma erode stat    rank-corr  best-3class  destroyed-vs-not")
for rho, b, d, sigma, erode, stat in results:
    tag = "   <- current method" if (sigma, erode, stat) == (6, 0, "mean") else ""
    print("%5.1f %5d %-7s %7.2f %10.0f%% %14.0f%%%s" % (sigma, erode, stat, rho, 100*b, 100*d, tag))
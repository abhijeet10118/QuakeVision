import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

import cv2, numpy as np, torch
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.encoders import get_preprocessing_fn

V = r"E:\training data\rescuenet_small\val"
model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=3)
model.load_state_dict(torch.load("road_damage_unet.pth", map_location="cpu")); model.eval()
prep = get_preprocessing_fn("resnet34", pretrained="imagenet")

names = sorted(os.path.splitext(f)[0] for f in os.listdir(V + r"\img"))
inter = np.zeros(2); union = np.zeros(2)
store = []
for k, n in enumerate(names):
    im = cv2.cvtColor(cv2.imread(f"{V}\\img\\{n}.jpg"), cv2.COLOR_BGR2RGB)
    lab = cv2.imread(f"{V}\\lab\\{n}.png", cv2.IMREAD_UNCHANGED)
    if lab.ndim == 3: lab = lab[..., 0]
    gt = np.zeros(lab.shape, np.int64); gt[lab == 7] = 1; gt[lab == 8] = 2
    h, w = gt.shape
    ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
    x = prep(cv2.copyMakeBorder(im, 0, ph, 0, pw, cv2.BORDER_REFLECT))
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float()
    with torch.no_grad():
        pred = model(x)[0].argmax(0).numpy()[:h, :w]
    for j, c in enumerate((1, 2)):
        inter[j] += ((pred == c) & (gt == c)).sum()
        union[j] += ((pred == c) | (gt == c)).sum()
    store.append((int((gt == 2).sum()), n, im, gt, pred))
    if (k + 1) % 20 == 0: print("  done", k + 1, flush=True)

print("\nRescueNet val, whole images (pixel-pooled): IoU clear %.3f, blocked %.3f" % tuple(inter / union))
print("share of pixels predicted blocked: %.2f%% | truly blocked: %.2f%%" % (
    100 * sum((s[4] == 2).sum() for s in store) / sum(s[4].size for s in store),
    100 * sum(s[0] for s in store) / sum(s[4].size for s in store)))

def paint(im, m):
    o = im.copy(); o[m == 1] = (0, 120, 255); o[m == 2] = (255, 0, 0); return o
rows = []
for _, n, im, gt, pred in sorted(store, key=lambda s: -s[0])[:4]:
    t = lambda a: cv2.resize(a, (400, 300), interpolation=cv2.INTER_NEAREST)
    rows.append(np.hstack([t(im), t(paint(im, gt)), t(paint(im, pred))]))
cv2.imwrite("sanity_check.png", cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
print("saved sanity_check.png (photo | truth | model; blue = clear road, red = blocked road)")
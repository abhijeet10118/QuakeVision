import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

import cv2, numpy as np, torch, csv, random
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.encoders import get_preprocessing_fn
from skimage.morphology import skeletonize

CELL, N_LABEL, OUT = 48, 40, "my_road_labels.csv"
before = cv2.imread("before.png"); after = cv2.imread("after.png")
H, W = before.shape[:2]
ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
prep = get_preprocessing_fn("resnet34", pretrained="imagenet")
model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
model.load_state_dict(torch.load("road_unet.pth", map_location="cpu")); model.eval()
rgb = cv2.cvtColor(before, cv2.COLOR_BGR2RGB)
x = prep(cv2.copyMakeBorder(rgb, 0, ph, 0, pw, cv2.BORDER_REFLECT))
x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float()
with torch.no_grad():
    mb = (torch.sigmoid(model(x))[0, 0].numpy()[:H, :W] > 0.5).astype(np.uint8)
skel = skeletonize(mb > 0).astype(np.uint8)

cells = [(y0, x0) for y0 in range(0, H, CELL) for x0 in range(0, W, CELL)
         if skel[y0:y0+CELL, x0:x0+CELL].sum() >= 15]
random.seed(1); random.shuffle(cells)
cells = cells[:N_LABEL]

done = {}
if os.path.exists(OUT):
    for r in csv.DictReader(open(OUT)):
        done[(int(r["y0"]), int(r["x0"]))] = r["my_label"]
def save():
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["y0", "x0", "my_label"])
        for (a, b), v in done.items(): w.writerow([a, b, v])

def view(c, k):
    y0, x0 = c; pad = 40
    ys, xs = max(0, y0 - pad), max(0, x0 - pad)
    ye, xe = min(H, y0 + CELL + pad), min(W, x0 + CELL + pad)
    b = cv2.resize(before[ys:ye, xs:xe], (400, 400)); a = cv2.resize(after[ys:ye, xs:xe], (400, 400))
    sx, sy = 400 / (xe - xs), 400 / (ye - ys)
    for im in (b, a):
        cv2.rectangle(im, (int((x0-xs)*sx), int((y0-ys)*sy)),
                      (int((x0+CELL-xs)*sx), int((y0+CELL-ys)*sy)), (0, 255, 255), 1)
    out = np.hstack([b, a])
    cv2.putText(out, "%d/%d  1 clear  2 partly blocked  3 blocked  s skip  u undo  q quit" % (k, len(cells)),
                (8, 392), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return out

k, hist = 0, []
while k < len(cells):
    c = cells[k]
    if c in done: k += 1; continue
    cv2.imshow("label", view(c, k + 1)); key = cv2.waitKey(0) & 0xFF
    if key == ord("q"): break
    elif key == ord("u") and hist:
        last = hist.pop(); done.pop(last, None); k = cells.index(last); save()
    elif key in (ord("1"), ord("2"), ord("3"), ord("s")):
        done[c] = {ord("1"): "clear", ord("2"): "partial", ord("3"): "blocked", ord("s"): "skip"}[key]
        hist.append(c); save(); k += 1
cv2.destroyAllWindows()
print("labelled %d of %d, saved to %s" % (len(done), len(cells), OUT))
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

import cv2, numpy as np, torch, csv, random
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.encoders import get_preprocessing_fn

N_LABEL = 40
OUT = "my_labels.csv"

before = cv2.imread("before.png")      # BGR, used directly for display
after  = cv2.imread("after.png")
H, W = before.shape[:2]

# rebuild the same building blobs (same ids as damage_buildings.csv)
model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
model.load_state_dict(torch.load("building_unet.pth", map_location="cpu")); model.eval()
prep = get_preprocessing_fn("resnet34", pretrained="imagenet")
ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
rgb = cv2.cvtColor(before, cv2.COLOR_BGR2RGB)
x = prep(cv2.copyMakeBorder(rgb, 0, ph, 0, pw, cv2.BORDER_REFLECT))
x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float()
with torch.no_grad():
    mask = (torch.sigmoid(model(x))[0, 0].numpy()[:H, :W] > 0.5).astype(np.uint8)
n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

# the same 73 buildings as in the damage CSV, shuffled with a fixed seed
ids = [int(r["id"]) for r in csv.DictReader(open("damage_buildings.csv"))]
random.seed(0)
random.shuffle(ids)
ids = ids[:N_LABEL]

# resume support
done = {}
if os.path.exists(OUT):
    for r in csv.DictReader(open(OUT)):
        done[int(r["id"])] = r["my_label"]

def save():
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "my_label"])
        for k, v in done.items():
            w.writerow([k, v])

def view(i, k):
    x0, y0 = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
    w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
    side = min(max(w, h) + 100, H, W)
    xs = int(np.clip(x0 + w // 2 - side // 2, 0, W - side))
    ys = int(np.clip(y0 + h // 2 - side // 2, 0, H - side))
    b = cv2.resize(before[ys:ys+side, xs:xs+side], (450, 450))
    a = cv2.resize(after[ys:ys+side, xs:xs+side],  (450, 450))
    m = cv2.resize((labels[ys:ys+side, xs:xs+side] == i).astype(np.uint8), (450, 450),
                   interpolation=cv2.INTER_NEAREST)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(b, cnts, -1, (0, 255, 255), 1)
    out = np.hstack([b, a])
    cv2.putText(out, "BEFORE (outlined)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(out, "AFTER", (458, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(out, "%d/%d   1 intact  2 damaged  3 destroyed  x bad blob  s skip  u undo  q quit"
                % (k, len(ids)), (8, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return out

k = 0
history = []
while k < len(ids):
    i = ids[k]
    if i in done:
        k += 1
        continue
    cv2.imshow("label", view(i, k + 1))
    key = cv2.waitKey(0) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("u"):
        if history:
            last = history.pop()
            done.pop(last, None)
            k = ids.index(last)
            save()
    elif key in (ord("1"), ord("2"), ord("3"), ord("x"), ord("s")):
        lab = {ord("1"): "intact", ord("2"): "damaged", ord("3"): "destroyed",
               ord("x"): "bad", ord("s"): "skip"}[key]
        done[i] = lab
        history.append(i)
        save()
        k += 1

cv2.destroyAllWindows()
print("labelled %d of %d. saved to %s" % (len(done), len(ids), OUT))
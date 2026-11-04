import os
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
import cv2, numpy as np, csv

IDS = [69, 65]
before = cv2.imread("before.png"); after = cv2.imread("after.png")
H, W = before.shape[:2]

# blob positions come from the saved building mask, rebuilt as in label_tool.py
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch, segmentation_models_pytorch as smp
from segmentation_models_pytorch.encoders import get_preprocessing_fn
model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
model.load_state_dict(torch.load("building_unet.pth", map_location="cpu")); model.eval()
prep = get_preprocessing_fn("resnet34", pretrained="imagenet")
ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
x = prep(cv2.copyMakeBorder(cv2.cvtColor(before, cv2.COLOR_BGR2RGB), 0, ph, 0, pw, cv2.BORDER_REFLECT))
x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float()
with torch.no_grad():
    mask = (torch.sigmoid(model(x))[0, 0].numpy()[:H, :W] > 0.5).astype(np.uint8)
n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

cols = []
for i in IDS:
    x0, y0 = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
    w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
    side = min(max(w, h) + 100, H, W)
    xs = int(np.clip(x0 + w // 2 - side // 2, 0, W - side))
    ys = int(np.clip(y0 + h // 2 - side // 2, 0, H - side))
    b = cv2.resize(before[ys:ys+side, xs:xs+side], (450, 450))
    a = cv2.resize(after[ys:ys+side, xs:xs+side], (450, 450))
    m = cv2.resize((labels[ys:ys+side, xs:xs+side] == i).astype(np.uint8), (450, 450), interpolation=cv2.INTER_NEAREST)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(b, cnts, -1, (0, 255, 255), 1)
    t = np.vstack([b, a])
    cv2.putText(t, "id %d" % i, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cols.append(t)
cv2.imwrite("check_ids.png", np.hstack(cols))
print("saved check_ids.png (top = before with outline, bottom = after)")
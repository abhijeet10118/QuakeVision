import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

import cv2, numpy as np, torch
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.encoders import get_preprocessing_fn

before = cv2.cvtColor(cv2.imread("before.png"), cv2.COLOR_BGR2RGB)
after  = cv2.cvtColor(cv2.imread("after.png"),  cv2.COLOR_BGR2RGB)
H, W = before.shape[:2]

model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
model.load_state_dict(torch.load("road_unet.pth", map_location="cpu")); model.eval()
prep = get_preprocessing_fn("resnet34", pretrained="imagenet")
ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32

def roads(img):
    x = prep(cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT))
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float()
    with torch.no_grad():
        return torch.sigmoid(model(x))[0, 0].numpy()[:H, :W]

pb, pa = roads(before), roads(after)
mb, ma = (pb > 0.5).astype(np.uint8), (pa > 0.5).astype(np.uint8)

# allow a few pixels of slack so thin edge shifts don't count as loss
near_after = cv2.dilate(ma, np.ones((9, 9), np.uint8))
lost = ((mb == 1) & (near_after == 0)).astype(np.uint8)

print("road share before: %.2f%%" % (100 * mb.mean()))
print("road share after:  %.2f%%" % (100 * ma.mean()))
print("share of before-roads lost: %.1f%%" % (100 * lost.sum() / max(mb.sum(), 1)))

canvas = after.copy()
canvas[ma > 0] = (0.5 * canvas[ma > 0] + 0.5 * np.array([0, 120, 255])).astype(np.uint8)  # roads still found: blue
canvas[lost > 0] = [255, 0, 0]                                                            # roads lost: red
out = np.hstack([before, canvas])
cv2.imwrite("road_change.png", cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
print("saved road_change.png")
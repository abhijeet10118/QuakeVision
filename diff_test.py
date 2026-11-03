import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

import cv2, numpy as np, torch
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.encoders import get_preprocessing_fn

before = cv2.cvtColor(cv2.imread("before.png"), cv2.COLOR_BGR2RGB)
after  = cv2.cvtColor(cv2.imread("after.png"),  cv2.COLOR_BGR2RGB)
print("before:", before.shape, "after:", after.shape)
assert before.shape == after.shape, "sizes differ - tell me and we'll fix it"

# building footprints from the BEFORE image
model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
model.load_state_dict(torch.load("building_unet.pth", map_location="cpu"))
model.eval()
prep = get_preprocessing_fn("resnet34", pretrained="imagenet")

H, W = before.shape[:2]
ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
x = prep(cv2.copyMakeBorder(before, 0, ph, 0, pw, cv2.BORDER_REFLECT))
x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float()
with torch.no_grad():
    mask = (torch.sigmoid(model(x))[0, 0].numpy()[:H, :W] > 0.5).astype(np.uint8)

# difference map: blur first so tiny noise doesn't count
b = cv2.GaussianBlur(before, (9, 9), 0).astype(np.float32)
a = cv2.GaussianBlur(after,  (9, 9), 0).astype(np.float32)
diff = np.abs(a - b).mean(axis=2)
diff_u8 = np.clip(diff * 4, 0, 255).astype(np.uint8)   # x4 to make it visible
heat = cv2.cvtColor(cv2.applyColorMap(diff_u8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)

# draw the before-footprint outlines in white
cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cv2.drawContours(heat, cnts, -1, (255, 255, 255), 1)

print("mean difference inside footprints: %.1f" % diff[mask > 0].mean())
print("mean difference outside footprints: %.1f" % diff[mask == 0].mean())

out = np.hstack([before, after, heat])
cv2.imwrite("diff_test.png", cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
print("saved diff_test.png")
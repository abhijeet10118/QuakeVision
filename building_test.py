import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

import cv2, numpy as np, torch
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.encoders import get_preprocessing_fn

model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
model.load_state_dict(torch.load("building_unet.pth", map_location="cpu"))
model.eval()
prep = get_preprocessing_fn("resnet34", pretrained="imagenet")

img = cv2.cvtColor(cv2.imread("after.png"), cv2.COLOR_BGR2RGB)
H, W = img.shape[:2]
print("image size:", H, W)

ph = (32 - H % 32) % 32
pw = (32 - W % 32) % 32
padded = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT)

x = prep(padded)
x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float()
with torch.no_grad():
    prob = torch.sigmoid(model(x))[0, 0].numpy()
prob = prob[:H, :W]

mask = (prob > 0.5).astype(np.uint8)
print("building share: %.2f%%" % (100 * mask.mean()))

over = img.copy()
over[mask > 0] = [0, 120, 255]
heat = cv2.applyColorMap((prob * 255).astype(np.uint8), cv2.COLORMAP_JET)
heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
out = np.hstack([img, heat, over])
cv2.imwrite("building_test_after.png", cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
print("saved building_test.png")
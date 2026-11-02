import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"   # same OpenMP workaround, built into the script
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

import cv2, numpy as np, torch
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.encoders import get_preprocessing_fn

# 1. load model
model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
model.load_state_dict(torch.load("road_unet.pth", map_location="cpu"))
model.eval()
prep = get_preprocessing_fn("resnet34", pretrained="imagenet")

# 2. load image
img = cv2.cvtColor(cv2.imread("before.png"), cv2.COLOR_BGR2RGB)
H, W = img.shape[:2]
print("image size:", H, W)

# 3. pad so height and width are divisible by 32 (reflect the edges)
ph = (32 - H % 32) % 32
pw = (32 - W % 32) % 32
padded = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT)

# 4. predict
x = prep(padded)
x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float()
with torch.no_grad():
    prob = torch.sigmoid(model(x))[0, 0].numpy()
prob = prob[:H, :W]                      # remove the padding again

mask = (prob > 0.5).astype(np.uint8)
print("road share: %.2f%%" % (100 * mask.mean()))

# 5. save a picture: photo | road probability | roads painted red
over = img.copy()
over[mask > 0] = [255, 0, 0]
heat = cv2.applyColorMap((prob * 255).astype(np.uint8), cv2.COLORMAP_JET)
heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
out = np.hstack([img, heat, over])
cv2.imwrite("road_test.png", cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
print("saved road_test.png")
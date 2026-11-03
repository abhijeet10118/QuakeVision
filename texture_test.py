import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

import cv2, numpy as np, torch
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.encoders import get_preprocessing_fn

before = cv2.cvtColor(cv2.imread("before.png"), cv2.COLOR_BGR2RGB)
after  = cv2.cvtColor(cv2.imread("after.png"),  cv2.COLOR_BGR2RGB)
H, W = before.shape[:2]

# building footprints from the BEFORE image
model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
model.load_state_dict(torch.load("building_unet.pth", map_location="cpu"))
model.eval()
prep = get_preprocessing_fn("resnet34", pretrained="imagenet")
ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
x = prep(cv2.copyMakeBorder(before, 0, ph, 0, pw, cv2.BORDER_REFLECT))
x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float()
with torch.no_grad():
    mask = (torch.sigmoid(model(x))[0, 0].numpy()[:H, :W] > 0.5).astype(np.uint8)

# match the after image's brightness/colour to the before image (per channel mean and std)
def match(src, ref):
    out = src.astype(np.float32)
    for c in range(3):
        s, r = src[..., c], ref[..., c]
        out[..., c] = (s - s.mean()) / (s.std() + 1e-6) * r.std() + r.mean()
    return np.clip(out, 0, 255).astype(np.uint8)

after_m = match(after, before)

# local texture = edge strength (Sobel gradient magnitude), smoothed
def texture(img):
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (3, 3), 0).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    return cv2.GaussianBlur(np.sqrt(gx**2 + gy**2), (0, 0), 6)

tb, ta = texture(before), texture(after_m)
change = ta - tb                      # positive = more broken-up texture than before

# colour-matched difference, for comparison
d = cv2.GaussianBlur(np.abs(after_m.astype(np.float32) - before.astype(np.float32)).mean(axis=2), (0, 0), 6)

def heat(v, scale):
    return cv2.cvtColor(cv2.applyColorMap(np.clip(v * scale, 0, 255).astype(np.uint8),
                        cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)

h1 = heat(np.clip(change, 0, None), 255 / max(np.percentile(change, 99), 1e-6))
h2 = heat(d, 255 / max(np.percentile(d, 99), 1e-6))
cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
for h in (h1, h2):
    cv2.drawContours(h, cnts, -1, (255, 255, 255), 1)

print("texture increase inside footprints:  %.2f" % change[mask > 0].mean())
print("texture increase outside footprints: %.2f" % change[mask == 0].mean())
print("colour-matched diff inside:  %.1f" % d[mask > 0].mean())
print("colour-matched diff outside: %.1f" % d[mask == 0].mean())

out = np.hstack([before, after_m, h1, h2])
cv2.imwrite("texture_test.png", cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
print("saved texture_test.png")
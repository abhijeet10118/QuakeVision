import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

import cv2, numpy as np, torch
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.encoders import get_preprocessing_fn
from skimage.morphology import skeletonize

MIN_ROAD_SEG = 150      # same speck filter as combined_damage.py
BLOCK_RADIUS = 7        # px around a lost-road segment treated as blocked
MIN_PIECE = 30          # ignore skeleton fragments shorter than this

before = cv2.cvtColor(cv2.imread("before.png"), cv2.COLOR_BGR2RGB)
after  = cv2.cvtColor(cv2.imread("after.png"),  cv2.COLOR_BGR2RGB)
H, W = before.shape[:2]
ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
prep = get_preprocessing_fn("resnet34", pretrained="imagenet")

model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
model.load_state_dict(torch.load("road_unet.pth", map_location="cpu")); model.eval()

def roads(img):
    x = prep(cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT))
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float()
    with torch.no_grad():
        return (torch.sigmoid(model(x))[0, 0].numpy()[:H, :W] > 0.5).astype(np.uint8)

mb, ma = roads(before), roads(after)
lost = ((mb == 1) & (cv2.dilate(ma, np.ones((9, 9), np.uint8)) == 0)).astype(np.uint8)
nl, ll, ls, _ = cv2.connectedComponentsWithStats(lost, connectivity=8)
lost_clean = np.zeros_like(lost)
for j in range(1, nl):
    if ls[j, cv2.CC_STAT_AREA] >= MIN_ROAD_SEG:
        lost_clean[ll == j] = 1

skel = skeletonize(mb > 0).astype(np.uint8)
blocked = cv2.dilate(lost_clean, cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE, (2*BLOCK_RADIUS+1, 2*BLOCK_RADIUS+1)))
skel_after = (skel & (1 - blocked)).astype(np.uint8)

def pieces(s):
    n, lab, st, _ = cv2.connectedComponentsWithStats(s, connectivity=8)
    keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= MIN_PIECE]
    sizes = sorted([int(st[i, cv2.CC_STAT_AREA]) for i in keep], reverse=True)
    return lab, keep, sizes

for name, s in (("BEFORE", skel), ("AFTER (blocked parts removed)", skel_after)):
    lab, keep, sizes = pieces(s)
    total = sum(sizes)
    print("%s: %d pieces, total length %d px, largest piece %d px (%.0f%% of total)"
          % (name, len(keep), total, sizes[0] if sizes else 0, 100 * sizes[0] / max(total, 1)))
    print("   top 5 piece sizes:", sizes[:5])

# picture: left = before network, right = after network with blocked zones in red
def draw(s, show_blocked):
    lab, keep, sizes = pieces(s)
    canvas = (before * 0.5).astype(np.uint8)
    big = max(keep, key=lambda i: (lab == i).sum()) if keep else None
    for i in keep:
        canvas[lab == i] = [0, 160, 255] if i == big else [255, 255, 0]   # largest = blue, others = yellow
    if show_blocked:
        canvas[(blocked > 0) & (skel > 0)] = [255, 0, 0]
    return cv2.dilate(canvas, np.ones((3, 3), np.uint8))

out = np.hstack([draw(skel, False), draw(skel_after, True)])
cv2.imwrite("road_network.png", cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
print("saved road_network.png (largest piece = blue, other pieces = yellow, blocked = red)")
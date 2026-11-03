import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

import cv2, numpy as np

before = cv2.cvtColor(cv2.imread("before.png"), cv2.COLOR_BGR2RGB)
after  = cv2.cvtColor(cv2.imread("after.png"),  cv2.COLOR_BGR2RGB)
H, W = before.shape[:2]
s = 0.5   # estimate at half size for speed

def prep(img):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    return cv2.equalizeHist(g).astype(np.float32) / 255   # equalize so colour change matters less

warp = np.eye(2, 3, dtype=np.float32)
crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
cc, warp = cv2.findTransformECC(prep(before), prep(after), warp, cv2.MOTION_AFFINE, crit, None, 5)
warp[:, 2] /= s    # convert the shift back to full resolution

print("match score (higher is better): %.3f" % cc)
print("shift in pixels: x=%.1f, y=%.1f" % (warp[0, 2], warp[1, 2]))
print("warp matrix:\n", warp)

aligned = cv2.warpAffine(after, warp, (W, H),
                         flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_REFLECT)
cv2.imwrite("after_aligned.png", cv2.cvtColor(aligned, cv2.COLOR_RGB2BGR))

# fringe check: before in red, after in cyan. Misaligned edges show coloured double lines.
def fringe(a, b):
    ga, gb = (cv2.cvtColor(i, cv2.COLOR_RGB2GRAY) for i in (a, b))
    return np.dstack([ga, gb, gb])

out = np.hstack([fringe(before, after), fringe(before, aligned)])
cv2.imwrite("align_test.png", cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
print("saved after_aligned.png and align_test.png")
import os
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
import cv2, numpy as np

CELL = 32

before = cv2.cvtColor(cv2.imread("before.png"), cv2.COLOR_BGR2RGB)
after  = cv2.cvtColor(cv2.imread("after.png"),  cv2.COLOR_BGR2RGB)
H, W = before.shape[:2]

def match(src, ref):                      # remove the global colour shift
    out = src.astype(np.float32)
    for c in range(3):
        s, r = src[..., c], ref[..., c]
        out[..., c] = (s - s.mean()) / (s.std() + 1e-6) * r.std() + r.mean()
    return np.clip(out, 0, 255).astype(np.uint8)

gb = cv2.cvtColor(before, cv2.COLOR_RGB2GRAY).astype(np.float32)
ga = cv2.cvtColor(match(after, before), cv2.COLOR_RGB2GRAY).astype(np.float32)

def texture(g):
    g = cv2.GaussianBlur(g, (3, 3), 0)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    return cv2.GaussianBlur(np.sqrt(gx**2 + gy**2), (0, 0), 6)

def ssim_map(a, b, sigma=3):
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    G = lambda z: cv2.GaussianBlur(z, (0, 0), sigma)
    m1, m2 = G(a), G(b)
    va, vb, cov = G(a*a) - m1*m1, G(b*b) - m2*m2, G(a*b) - m1*m2
    return ((2*m1*m2 + C1) * (2*cov + C2)) / ((m1**2 + m2**2 + C1) * (va + vb + C2))

def z(a): return (a - a.mean()) / (a.std() + 1e-9)
score = (z(texture(ga) - texture(gb)) + z(1 - ssim_map(gb, ga))) / 2

# average inside each cell
rows, cols = H // CELL, W // CELL
cells = score[:rows*CELL, :cols*CELL].reshape(rows, CELL, cols, CELL).mean(axis=(1, 3))
cz = (cells - cells.mean()) / (cells.std() + 1e-9)

# colour: green = least change, orange = middle, red = most change (relative to this image)
colour = np.zeros((rows, cols, 3), np.uint8)
colour[cz < -0.5] = (0, 200, 0)
colour[(cz >= -0.5) & (cz < 0.5)] = (255, 160, 0)
colour[cz >= 0.5] = (255, 0, 0)
big = cv2.resize(colour, (cols*CELL, rows*CELL), interpolation=cv2.INTER_NEAREST)

canvas = after.copy()
canvas[:rows*CELL, :cols*CELL] = cv2.addWeighted(after[:rows*CELL, :cols*CELL], 0.55, big, 0.45, 0)
cv2.imwrite("pixel_damage.png", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))

print("cells:", rows * cols)
print("share green / orange / red: %.0f%% / %.0f%% / %.0f%%" % (
    100 * np.mean(cz < -0.5), 100 * np.mean((cz >= -0.5) & (cz < 0.5)), 100 * np.mean(cz >= 0.5)))
print("saved pixel_damage.png")
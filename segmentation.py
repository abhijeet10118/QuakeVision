import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.encoders import get_preprocessing_fn

# ---------------- Config ----------------
IMAGE_PATH = "before.png"
CHECKPOINT = "building_unet.pth"     # created after training (next step)
ENCODER    = "resnet34"
THRESHOLD  = 0.5
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- Model ----------------
def build_model():
    model = smp.Unet(
        encoder_name=ENCODER,
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
    )
    if os.path.exists(CHECKPOINT):
        model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
        print(f"Loaded trained weights from {CHECKPOINT}")
    else:
        print("WARNING: no checkpoint found. Decoder is untrained, "
              "so the mask will be meaningless noise.")
    return model.to(DEVICE).eval()

# ---------------- Inference ----------------
def predict_mask(model, img_rgb):
    h, w = img_rgb.shape[:2]

    # Preprocess like the encoder was trained
    prep = get_preprocessing_fn(ENCODER, pretrained="imagenet")
    x = prep(img_rgb)
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE)

    # U-Net needs H and W divisible by 32, so pad then crop back
    pad_h = (32 - h % 32) % 32
    pad_w = (32 - w % 32) % 32
    x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")

    with torch.no_grad():
        logits = model(x)

    prob = torch.sigmoid(logits)[0, 0, :h, :w].cpu().numpy()
    return prob

# ---------------- Visualization ----------------
def make_overlay(img_rgb, mask, color=(255, 0, 0), alpha=0.45):
    overlay = img_rgb.copy()
    overlay[mask == 1] = color
    blended = cv2.addWeighted(overlay, alpha, img_rgb, 1 - alpha, 0)

    # Draw crisp outlines around each building
    contours, _ = cv2.findContours(mask.astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(blended, contours, -1, (255, 255, 0), 1)
    return blended

# ---------------- Main ----------------
def main():
    img_bgr = cv2.imread(IMAGE_PATH)
    assert img_bgr is not None, f"Could not read {IMAGE_PATH}"
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    print("Image shape:", img.shape)

    model = build_model()
    prob = predict_mask(model, img)
    print(f"prob min={prob.min():.3f} max={prob.max():.3f} mean={prob.mean():.3f}")

    mask = (prob > THRESHOLD).astype(np.uint8)
    print(f"Building coverage: {mask.mean() * 100:.1f}% of pixels")

    overlay = make_overlay(img, mask)
    heatmap = cv2.applyColorMap((prob * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    # Save results
    cv2.imwrite("mask.png", mask * 255)
    cv2.imwrite("overlay.png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    cv2.imwrite("heatmap.png", cv2.cvtColor(heatmap, cv2.COLOR_RGB2BGR))

    # Side-by-side: original | mask | overlay
    mask_rgb = np.stack([mask * 255] * 3, axis=-1).astype(np.uint8)
    combined = np.hstack([img, mask_rgb, overlay])
    cv2.imwrite("comparison.png", cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
    print("Saved: mask.png, overlay.png, heatmap.png, comparison.png")

if __name__ == "__main__":
    main()
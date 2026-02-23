# -*- coding: utf-8 -*-
"""
Wrapper script that calls MedSAM_Inference.py and calculates average RGB

Usage:
python imaging.py -i <image_path> --box "[328, 628, 652, 1318]"
"""

import subprocess
import sys
import numpy as np
from skimage import io
import argparse
import matplotlib.pyplot as plt

image_name="sample_brown.png"
box = "[328, 628, 652, 1318]"  # Example bounding box (x1, y1, x2, y2)

# Build command to call MedSAM_Inference.py
cmd = [
        sys.executable,
        "MedSAM/MedSAM_Inference.py",
        "-i", image_name,
        "-o", "./",
        "--box", box
    ]
    
print("Calling MedSAM_Inference.py...")
print(f"Command: {' '.join(cmd)}")

result = subprocess.run(cmd, capture_output=True, text=True)

# Calculate average RGB values
image = io.imread("seg_" + image_name)  # Assuming the segmented image is saved with this name

# Calculate average RGB values (excluding black background)
if image.ndim == 3 and image.shape[2] == 3:
    # Create mask for non-black pixels
    non_black_mask = ~np.all(image == 0, axis=2)
    
    # Extract only non-black pixels
    non_black_pixels = image[non_black_mask]
    
    if len(non_black_pixels) > 0:
        avg_rgb = np.mean(non_black_pixels, axis=0)
        R, G, B = avg_rgb[0], avg_rgb[1], avg_rgb[2]
        print(f"Average RGB values: R={R:.2f}, G={G:.2f}, B={B:.2f}")
    else:
        print("No segmented pixels found!")

# Intensity
intensity = (1/3) * (R + G + B)
print(f"Intensity (I): {intensity:.2f}")
        
# Saturation
saturation = 1 - (3 / (R + G + B)) * min(R, G, B)
print(f"Saturation (S): {saturation:.4f}")
        
# Hue
numerator = 0.5 * ((R - G) + (R - B))
denominator = np.sqrt((R - G)**2 + (R - B) * (G - B))
if denominator != 0:
    hue_radians = np.arccos(np.clip(numerator / denominator, -1, 1))
    hue_degrees = np.degrees(hue_radians)
    print(f"Hue (H): {hue_degrees:.2f} degrees ({hue_radians:.4f} radians)")
else:
    print("Hue (H): Undefined (denominator is zero)")

# Bronk score calculation
def calculate_bronk_score(hue, sat, inten):
    """
    Returns (score, reasoning) using the three-step Bronk decision logic.
    hue  : 0–360 degrees
    sat  : 0–1
    inten: 0–255
    """
    inten_norm = inten / 255.0
    reasons = []

    # Step 1 — Saturation check
    if sat < 0.12:
        score = 2
        reasons.append(f"Low saturation (S={sat:.3f} < 0.12)")
        reasons.append("→ likely clear/white  →  base score 2")
    # Step 2 — Hue check
    elif 30 <= hue < 65:
        score = 3
        reasons.append(f"Hue {hue:.1f}° in 30–65° range")
        reasons.append("→ base score 3")
    elif 65 <= hue < 100:
        score = 4
        reasons.append(f"Hue {hue:.1f}° in 65–100° range")
        reasons.append("→ base score 4")
    elif hue >= 100 and sat > 0.20:
        score = 5
        reasons.append(f"Hue {hue:.1f}° ≥ 100° with high S={sat:.3f}")
        reasons.append("→ base score 5")
    else:
        score = 2
        reasons.append(f"Hue {hue:.1f}°, S={sat:.3f} (no strong match)")
        reasons.append("→ base score 2")

    # Step 3 — Intensity modifier
    if inten_norm > 0.78:
        score = max(1, score - 1)
        reasons.append(f"High intensity ({inten:.1f}/255 > 199)")
        reasons.append("→ downgrade  −1")
    elif inten_norm < 0.59 and sat > 0.30:
        score = min(5, score + 1)
        reasons.append(f"Low intensity ({inten:.1f}/255 < 150) + high S={sat:.3f}")
        reasons.append("→ upgrade  +1")
    else:
        reasons.append(f"Intensity {inten:.1f}/255 — no adjustment")

    return score, reasons

# Hue distribution histogram weighted by intensity (segmented pixels only)
if image.ndim == 3 and image.shape[2] == 3 and len(non_black_pixels) > 0:
    pixels = non_black_pixels.astype(float)
    R_p, G_p, B_p = pixels[:, 0], pixels[:, 1], pixels[:, 2]

    # Per-pixel intensity (HSI model)
    intensity_per_pixel = (R_p + G_p + B_p) / 3.0

    # Per-pixel hue (HSI model)
    num = 0.5 * ((R_p - G_p) + (R_p - B_p))
    den = np.sqrt((R_p - G_p)**2 + (R_p - B_p) * (G_p - B_p))
    valid = den != 0
    hue_per_pixel = np.zeros(len(pixels))
    hue_per_pixel[valid] = np.degrees(np.arccos(np.clip(num[valid] / den[valid], -1, 1)))
    # Adjust for B > G quadrant
    hue_per_pixel[B_p > G_p] = 360.0 - hue_per_pixel[B_p > G_p]

    # Histogram: 360 bins (one per degree), weighted by intensity
    num_bins = 360
    hue_hist, hue_edges = np.histogram(
        hue_per_pixel, bins=num_bins, range=(0, 360), weights=intensity_per_pixel
    )

    from matplotlib.colors import hsv_to_rgb
    from matplotlib.gridspec import GridSpec

    bin_centers = (hue_edges[:-1] + hue_edges[1:]) / 2.0

    # Build hue gradient image (1 x 360 RGB) for the color bar
    gradient = hsv_to_rgb(
        np.column_stack([np.linspace(0, 1, 360),
                         np.ones(360),
                         np.ones(360)])
    )[np.newaxis, :, :]  # shape (1, 360, 3)

    # Bronk score
    bronk_score, bronk_reasons = calculate_bronk_score(hue_degrees, saturation, intensity)
    print(f"BronkoTest Score: {bronk_score}")
    for r in bronk_reasons:
        print(f"  {r}")

    # Layout: histogram + gradient on left, score box on right
    fig = plt.figure(figsize=(14, 5.5))
    gs = GridSpec(2, 2, figure=fig,
                  width_ratios=[3, 1], height_ratios=[20, 1],
                  hspace=0.08, wspace=0.35)

    ax      = fig.add_subplot(gs[0, 0])
    ax_grad = fig.add_subplot(gs[1, 0])
    ax_score = fig.add_subplot(gs[:, 1])

    # Plain histogram bars
    ax.bar(bin_centers, hue_hist, width=1.0, color="steelblue", edgecolor="none")
    ax.set_title("Hue Distribution (Intensity-Weighted, Segmented Region)")
    ax.set_ylabel("Intensity-Weighted Count")
    ax.set_xlim(0, 360)
    ax.set_xticks(range(0, 361, 30))
    ax.tick_params(labelbottom=False)

    # Gradient color bar
    ax_grad.imshow(gradient, aspect="auto", extent=[0, 360, 0, 1])
    ax_grad.set_xlim(0, 360)
    ax_grad.set_xticks(range(0, 361, 30))
    ax_grad.set_xlabel("Hue (degrees)")
    ax_grad.set_yticks([])

    # Bronk score box
    ax_score.set_xlim(0, 1)
    ax_score.set_ylim(0, 1)
    ax_score.axis("off")

    score_colors = {1: "#d0f0ff", 2: "#b8e8b8", 3: "#fff0a0", 4: "#ffc880", 5: "#ff8080"}
    box_color = score_colors.get(bronk_score, "#eeeeee")

    ax_score.add_patch(plt.Rectangle((0.05, 0.05), 0.90, 0.90,
                                     facecolor=box_color, edgecolor="#555555",
                                     linewidth=1.5, transform=ax_score.transAxes,
                                     clip_on=False))

    ax_score.text(0.50, 0.88, "BronkoTest Score",
                  ha="center", va="top", fontsize=11, fontweight="bold",
                  transform=ax_score.transAxes)
    ax_score.text(0.50, 0.72, str(bronk_score),
                  ha="center", va="top", fontsize=44, fontweight="bold",
                  color="#333333", transform=ax_score.transAxes)

    reason_text = "\n".join(bronk_reasons)
    ax_score.text(0.50, 0.44, reason_text,
                  ha="center", va="top", fontsize=7.5, color="#444444",
                  transform=ax_score.transAxes, linespacing=1.5)

    plt.savefig("hue_histogram.png", bbox_inches="tight")
    print("Hue histogram saved as hue_histogram.png")
    plt.show()

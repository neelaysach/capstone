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

image_name="sample_green.png"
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


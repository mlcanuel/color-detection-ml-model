import cv2
import numpy as np

def prepare_features_from_rgb(r,g,b):

    # Normalize RGB
    red_norm = r / 255.0
    green_norm = g / 255.0
    blue_norm = b / 255.0

    # Ratios
    r_g_ratio = r / (g + 1)
    g_b_ratio = g / (b + 1)
    b_r_ratio = b / (r + 1)

    # Differences
    r_minus_g = red_norm - green_norm
    g_minus_b = green_norm - blue_norm
    b_minus_r = blue_norm - red_norm

    # HSV conversion exactly like training
    hsv = cv2.cvtColor(np.uint8([[[r, g, b]]]), cv2.COLOR_RGB2HSV)[0][0]
    hue_norm = hsv[0] / 179.0
    sat_norm = hsv[1] / 255.0
    val_norm = hsv[2] / 255.0

    # Sin/Cos for hue
    hue_sin = np.sin(2 * np.pi * hue_norm)
    hue_cos = np.cos(2 * np.pi * hue_norm)

    # Squares & products
    sat_sq = sat_norm ** 2
    val_sq = val_norm ** 2
    sat_val_product = sat_norm * val_norm

    # Feature vector in same order as training
    features = [
        red_norm, green_norm, blue_norm,
        r_g_ratio, g_b_ratio, b_r_ratio,
        r_minus_g, g_minus_b, b_minus_r,
        hue_norm, sat_norm, val_norm,
        hue_sin, hue_cos,
        sat_sq, val_sq, sat_val_product
    ]

    return features



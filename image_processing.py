import cv2
import numpy as np

def normalize_drone_photo(image, target_size=(640, 640)):
    """
    Normalizes overexposure, harsh shadows, haze, and AWB color shifts in drone shots.
    Outputs a letterboxed 640x640 frame with preserved aspect ratio and natural colors.
    
    :param image: Input image array (BGR format read via OpenCV)
    :param target_size: Output resolution tuple (width, height), default (640, 640)
    :return: Processed, standardized uint8 numpy image array
    """
    # ----------------------------------------------------------------------
    # STEP 1: Gamma Correction (Neutralize Glare & Blown Highlights)
    # Reduces specular highlights on water/metal without darkening the frame.
    # ----------------------------------------------------------------------
    gamma = 0.85
    inv_gamma = 1.0 / gamma
    lut = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    gamma_corrected = cv2.LUT(image, lut)

    # ----------------------------------------------------------------------
    # STEP 2: LAB-Space CLAHE (Balance Shadows & Dynamic Range)
    # Applied strictly to the Luminance (L) channel so native colors aren't shifted.
    # ----------------------------------------------------------------------
    lab = cv2.cvtColor(gamma_corrected, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # clipLimit=1.5 prevents unnatural noise; tileGridSize=(8,8) balances local contrast
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    l_balanced = clahe.apply(l)
    
    lab_balanced = cv2.merge((l_balanced, a, b))
    bgr_balanced = cv2.cvtColor(lab_balanced, cv2.COLOR_LAB2BGR)

    # ----------------------------------------------------------------------
    # STEP 3: Gray-World Normalization (Correct Weather & Light Temperature Shifts)
    # Neutralizes blue overcast haze or golden-hour tint back to natural daylight.
    # ----------------------------------------------------------------------
    b_chan, g_chan, r_chan = cv2.split(bgr_balanced.astype(np.float32))
    
    mean_b = np.mean(b_chan)
    mean_g = np.mean(g_chan)
    mean_r = np.mean(r_chan)
    gray_mean = (mean_b + mean_g + mean_r) / 3.0

    b_scaled = np.clip(b_chan * (gray_mean / (mean_b + 1e-5)), 0, 255)
    g_scaled = np.clip(g_chan * (gray_mean / (mean_g + 1e-5)), 0, 255)
    r_scaled = np.clip(r_chan * (gray_mean / (mean_r + 1e-5)), 0, 255)
    
    natural_balanced = cv2.merge([b_scaled, g_scaled, r_scaled]).astype(np.uint8)

    # ----------------------------------------------------------------------
    # STEP 4: Aspect-Ratio Letterbox Padding to 640x640
    # Resizes the image without stretching/squishing objects, padding with
    # neutral gray (114, 114, 114) for optimal YOLO feature extraction.
    # ----------------------------------------------------------------------
    h, w = natural_balanced.shape[:2]
    scale = min(target_size[0] / h, target_size[1] / w)
    nh, nw = int(h * scale), int(w * scale)
    
    resized = cv2.resize(natural_balanced, (nw, nh), interpolation=cv2.INTER_AREA)
    
    # 114 is standard neutral gray fill used in YOLO training letterboxing
    standardized_img = np.full((target_size[1], target_size[0], 3), 114, dtype=np.uint8)
    top = (target_size[1] - nh) // 2
    left = (target_size[0] - nw) // 2
    standardized_img[top:top+nh, left:left+nw] = resized

    return standardized_img

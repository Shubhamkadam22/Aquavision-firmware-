import os

# Paths
MODEL_PATH = os.path.join("models", "best.onnx")
RAW_DIR = "captured_images"
DETECT_DIR = "detections"

# Camera Settings
DISPLAY_W = 1920
DISPLAY_H = 1080
IR_PIN = 18

# Model & Loop Settings
CONF_THRESH = 0.25
NMS_THRESH = 0.45
CAPTURE_INTERVAL = 2.0  # 0.5 FPS (Every 2 seconds)
import time
from gpiozero import OutputDevice
from picamera2 import Picamera2
import config

class CameraSystem:
    def __init__(self):
        # Engage IR-Cut filter (False keeps physical filter active)
        self.ir_filter_pin = OutputDevice(config.IR_PIN, initial_value=False)
        print("☀️ [Hardware] IR-Cut Filter Engaged.")

        # Initialize Camera
        print("📷 [Camera] Initializing IMX708 sensor...")
        self.picam = Picamera2()
        
        # Configure preview with fixed frame rate and controls to prevent overexposure
        cam_config = self.picam.create_preview_configuration(
            main={"size": (config.DISPLAY_W, config.DISPLAY_H), "format": "RGB888"},
            controls={
                "FrameDurationLimits": (33333, 33333), # Forces 30 FPS fixed timing
                "AeEnable": True,                      # Enable Auto Exposure
                "AwbEnable": True                      # Enable Auto White Balance
            }
        )
        self.picam.configure(cam_config)
        self.picam.start()
        
        # Give the sensor 3 seconds to let AGC (Auto Gain Control) stabilize
        print("⏳ [Camera] Allowing AGC and Auto-Exposure to settle...")
        time.sleep(3.0)

    def capture_frame(self):
        # Read the latest array from the active camera stream
        return self.picam.capture_array()

    def release(self):
        self.picam.stop()
        print("✅ Camera hardware released.")
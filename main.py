import os
import time
import cv2
import config
from hardware import CameraSystem
from detector import YOLOv11Detector

def main():
    os.makedirs(config.RAW_DIR, exist_ok=True)
    os.makedirs(config.DETECT_DIR, exist_ok=True)

    camera = CameraSystem()
    detector = YOLOv11Detector()

    print("\n🚀 [System] Batch capture pipeline running...")
    frame_count = 0

    try:
        while True:
            loop_start = time.time()
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            frame_count += 1

            # 1. Capture 1080p frame from hardware
            frame = camera.capture_frame()

            # 2. Save raw unannotated image
            raw_filename = os.path.join(config.RAW_DIR, f"cap_{timestamp}_{frame_count}.jpg")
            cv2.imwrite(raw_filename, frame)

            # 3. Run ONNX Inference
            boxes, scores, class_names = detector.run_inference(frame)

            # 4. Annotate and save if objects detected
            if len(boxes) > 0:
                annotated_frame = frame.copy()
                for (x, y, w, h), score, label_name in zip(boxes, scores, class_names):
                    # Draw Bounding Box (Bright Green)
                    cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
                    
                    # Draw Label Text Box Background
                    text = f"{label_name} {score:.2f}"
                    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                    cv2.rectangle(annotated_frame, (x, max(0, y - 30)), (x + text_w, max(30, y)), (0, 255, 0), -1)
                    
                    # Draw Text (Black text over green background)
                    cv2.putText(
                        annotated_frame,
                        text,
                        (x, max(22, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 0),
                        2
                    )

                detect_filename = os.path.join(config.DETECT_DIR, f"det_{timestamp}_{frame_count}.jpg")
                cv2.imwrite(detect_filename, annotated_frame)
                print(f"🎯 [{timestamp}] DETECTED {len(boxes)} object(s): {class_names} -> Saved")
            else:
                print(f"📸 [{timestamp}] Frame Saved -> {raw_filename} (No objects)")

            elapsed = time.time() - loop_start
            time.sleep(max(0.0, config.CAPTURE_INTERVAL - elapsed))

    except KeyboardInterrupt:
        print("\n🛑 Stopping execution...")
    finally:
        camera.release()

if __name__ == "__main__":
    main()
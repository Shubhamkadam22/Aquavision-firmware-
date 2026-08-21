import ast
import cv2
import numpy as np
import onnxruntime as ort
import config

class YOLOv11Detector:
    def __init__(self):
        print(f"🤖 [Engine] Loading ONNX model from {config.MODEL_PATH}...")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.session = ort.InferenceSession(config.MODEL_PATH, sess_options=opts)
        self.input_name = self.session.get_inputs()[0].name

        # DYNAMIC CLASS LOADING: Extract metadata embedded inside the ONNX file
        self.class_names = self._load_classes_from_metadata()
        print(f"🏷️ [Metadata] Automatically loaded {len(self.class_names)} classes: {self.class_names}")

    def _load_classes_from_metadata(self):
        """Extracts class labels stored inside ONNX model metadata."""
        meta = self.session.get_modelmeta().custom_metadata_map
        if "names" in meta:
            try:
                # Parse metadata string representation of dictionary: e.g. "{0: 'cat', 1: 'dog'}"
                names_dict = ast.literal_eval(meta["names"])
                return [names_dict[i] for i in sorted(names_dict.keys())]
            except Exception as e:
                print(f"⚠️ Failed to parse metadata 'names': {e}")
        
        print("⚠️ No embedded class names found in ONNX metadata. Falling back to generic IDs.")
        return []

    def run_inference(self, frame_1080p):
        h_orig, w_orig, _ = frame_1080p.shape

        # 1. Convert BGR to RGB for YOLO network
        rgb_1080p = cv2.cvtColor(frame_1080p, cv2.COLOR_BGR2RGB)
        rgb_640p = cv2.resize(rgb_1080p, (640, 640))

        # 2. Normalize and Transpose to NCHW
        input_data = rgb_640p.astype(np.float32) / 255.0
        input_data = np.transpose(input_data, (2, 0, 1))
        input_tensor = np.expand_dims(input_data, axis=0)

        # 3. Model Inference Execution
        outputs = self.session.run(None, {self.input_name: input_tensor})
        if len(outputs) == 0:
            return [], [], []

        # 4. Unpack and Transpose Tensor to [8400, channels]
        preds = np.squeeze(outputs[0])
        if preds.ndim == 3:
            preds = preds[0]
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T

        # 5. Extract Box Coordinates and Class Probabilities
        boxes_data = preds[:, :4]
        scores_matrix = preds[:, 4:]

        # Dynamic class handling for single vs multi-class models
        if scores_matrix.shape[1] == 1:
            confidences = scores_matrix[:, 0]
            class_indices = np.zeros(len(confidences), dtype=int)
        else:
            class_indices = np.argmax(scores_matrix, axis=1)
            confidences = np.max(scores_matrix, axis=1)

        # Filter by Confidence Threshold
        valid_mask = confidences > config.CONF_THRESH
        filtered_boxes = boxes_data[valid_mask]
        filtered_conf = confidences[valid_mask]
        filtered_cls = class_indices[valid_mask]

        if len(filtered_boxes) == 0:
            return [], [], []

        # 6. Scale Box Coordinates to Original 1080p Frame
        scale_x = w_orig / 640.0
        scale_y = h_orig / 640.0
        boxes_out, raw_scores, class_ids = [], [], []

        for box, score, cls_id in zip(filtered_boxes, filtered_conf, filtered_cls):
            cx, cy, w, h = box[0], box[1], box[2], box[3]

            if w < 10 or h < 10:
                continue

            x1 = int((cx - (w / 2.0)) * scale_x)
            y1 = int((cy - (h / 2.0)) * scale_y)
            bw = int(w * scale_x)
            bh = int(h * scale_y)

            # Ignore top-left corner artifacts
            if x1 <= 15 and y1 <= 15:
                continue

            x1 = max(0, min(x1, w_orig - 1))
            y1 = max(0, min(y1, h_orig - 1))

            boxes_out.append([x1, y1, bw, bh])
            raw_scores.append(float(score))
            class_ids.append(int(cls_id))

        # 7. Apply Non-Maximum Suppression (NMS)
        final_boxes, final_scores, final_classes = [], [], []
        if len(boxes_out) > 0:
            indices = cv2.dnn.NMSBoxes(
                boxes_out, raw_scores, config.CONF_THRESH, config.NMS_THRESH
            )
            if len(indices) > 0:
                for idx in np.array(indices).flatten():
                    final_boxes.append(boxes_out[idx])
                    final_scores.append(raw_scores[idx])
                    
                    c_id = class_ids[idx]
                    
                    # Dynamically get class label from ONNX metadata if available
                    if c_id < len(self.class_names):
                        label = self.class_names[c_id]
                    else:
                        label = f"Class_{c_id}"
                        
                    final_classes.append(label)

        return final_boxes, final_scores, final_classes
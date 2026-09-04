# 🌊 Aquavision Firmware — Operational Flow

> **Execution Lifecycle & System Dynamics**

---

## 📌 High-Level Firmware Flow

When the Raspberry Pi 5 powers on, the firmware runs as a continuous, non-blocking loop across five distinct operational phases:

```markdown
# 🌊 Aquavision Firmware — Operational Flow

> **Execution Lifecycle & System Dynamics**

---

## 📌 High-Level Firmware Flow

When the Raspberry Pi 5 powers on, the firmware runs as a continuous, non-blocking loop across five distinct operational phases:


```
# 🌊 Aquavision Firmware — Operational Flow

> **Execution Lifecycle & System Dynamics**

---

### 📌 High-Level Firmware Flow

* **Phase 1: Boot & Initialization**  
  *Loads configs, opens APM 2.8 serial port, loads YOLO model, warms up camera.*
* ⬇️
* **Phase 2: Sensor & Telemetry Polling**  
  *Captures camera frame and pulls GPS + flight attitude from APM 2.8 via MAVLink.*
* ⬇️
* **Phase 3: Preprocessing Pipeline**  
  *Normalizes lighting (Gamma LUT + LAB CLAHE + Gray-World filter).*
* ⬇️
* **Phase 4: AI Inference & Edge Detection**  
  *Runs YOLO detection, identifies debris, binds bounding boxes to telemetry.*
* ⬇️
* **Phase 5: Cloud & Database Synchronization**  
  *Uploads image to Supabase Storage and inserts records into PostgreSQL.*
* 🔁 *(Continuous Loop: System resets back to Phase 2 for the next frame)*

---

### 🔄 Detailed Operational Flow Breakdown

| Phase | Action | Purpose |
| :--- | :--- | :--- |
| **1. Boot & Init** | Environment & Hardware Handshake | Reads `.env`, connects to APM 2.8 serial link, loads model weights into Pi 5 memory. |
| **2. Sensor Polling** | Capture Frame & Telemetry | Grabs camera frame and polls GPS coordinates, altitude, pitch, roll, and yaw via MAVLink. |
| **3. Preprocessing** | Optical Light Normalization | Applies Gamma LUT ($\gamma=0.85$), LAB CLAHE, and Gray-World color balance to fix glare/shadows. |
| **4. Edge Detection** | YOLO Model Inference | Executes single-stage object detection, measures confidence scores, and tags spatial data. |
| **5. Cloud Sync** | Asynchronous Upload | Transmits frame to Supabase Storage and writes detection JSON payload into PostgreSQL. |

---

### 📄 License


```

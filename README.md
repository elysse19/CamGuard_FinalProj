# CamGuard: Motion-Triggered Intruder Detector and Real-Time Object Tracker

**CSC 126 – Graphics and Visual Computing | Final Project**

## 1. Project Description

**CamGuard** is a computer vision-based security monitoring application developed using Python, OpenCV, and YOLOv8.

The system monitors a live webcam feed or recorded video, detects movement, identifies people, captures snapshots, and records video footage when motion occurs.

For the final project, the original midterm application was improved by integrating a custom-trained YOLOv8 Nano object detection model. This enhancement allows CamGuard to identify people within the camera frame instead of relying only on motion detection.

**Real-world problem:** Continuous video recording consumes storage and makes important events difficult to review. CamGuard addresses this by using motion-triggered recording and person detection to assist with monitoring.

## 2. Project Objectives

- Detect movement in a camera feed using OpenCV.
- Identify people using a trained YOLOv8 object detection model.
- Display bounding boxes and confidence scores around detected people.
- Capture timestamped snapshots when motion is detected.
- Record video only when movement occurs.
- Demonstrate and evaluate the improved system using unseen images and video input.

## 3. System Features

- **Motion Detection** – Detects changes between video frames and marks moving regions with bounding boxes.
- **YOLOv8 Person Detection** – Identifies people and displays bounding boxes with confidence scores.
- **Snapshot / Evidence Capture** – Saves timestamped images when motion is detected in `snapshots/`.
- **Motion-Triggered Recording** – Automatically records during movement and stops after a period of inactivity in `recordings/`.
- **Live Timestamp and Date Overlay** – Displays the current date and time on the video feed.
- **Face Detection** – Uses OpenCV Haar Cascade to detect faces within selected moving regions.
- **Motion Mask Window** – Displays the black-and-white motion mask used to identify movement.

## 4. Technologies and Computer Vision Techniques

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Video processing, motion detection, face detection, and recording |
| YOLOv8 Nano | Person object detection |
| Ultralytics | YOLOv8 model training and inference |
| NumPy | Image and array processing |
| Google Colab | Model training using GPU acceleration |
| Roboflow Universe | Public person detection dataset |

### OpenCV Techniques

| Technique | Purpose | Functions |
|---|---|---|
| Image Processing | Grayscale conversion, blurring, and background comparison | `cv2.cvtColor`, `cv2.GaussianBlur`, `cv2.absdiff`, `cv2.accumulateWeighted` |
| Image Segmentation | Creates a binary motion mask | `cv2.threshold`, `cv2.dilate` |
| Contour Detection | Finds moving regions and their bounding boxes | `cv2.findContours`, `cv2.contourArea`, `cv2.boundingRect` |
| Haar Cascade | Detects faces in selected moving regions | `cv2.CascadeClassifier`, `detectMultiScale` |
| Drawing Overlays | Displays boxes, labels, and timestamps | `cv2.rectangle`, `cv2.putText` |

### YOLOv8 Technique

CamGuard uses YOLOv8 Nano (`yolov8n.pt`) as its person detection model. The trained model is loaded from `models/best.pt`.

The model performs inference on frames when motion is detected. Detected people are displayed with bounding boxes and confidence scores.

## 5. System Workflow

1. CamGuard opens a webcam or recorded video.
2. OpenCV processes the frames and detects movement.
3. When movement is detected, YOLOv8 examines the frame for people.
4. Detected people are marked with bounding boxes and confidence scores.
5. CamGuard captures snapshots and starts motion-triggered recording.
6. Recording automatically stops after the configured period without movement.

**Important:** Person detection identifies the object class `Person`. It does not independently determine whether a person is an intruder or an authorized individual.

## 6. Dataset Preparation

The project uses the publicly available **People Detection Dataset** from Roboflow Universe.

- **Dataset:** People Detection Dataset
- **Workspace:** people-detection-qnzez
- **Project:** people-detection-kpqn3
- **Dataset Version:** 6 (`2023-04-26 5:30pm`)
- **Exported:** December 11, 2023 at 5:10 PM GMT (via Roboflow)
- **Format:** YOLOv8
- **License:** CC BY 4.0
- **Classes:** 1 (`Person`)
- **Total Images:** 3,400

### Dataset Split

| Dataset Split | Number of Images |
|---|---:|
| Training | 2,735 |
| Validation | 336 |
| Testing | 329 |
| **Total** | **3,400** |

The dataset contains images and corresponding bounding-box annotations organized into training, validation, and testing folders.

**Dataset Source:**  
https://universe.roboflow.com/people-detection-qnzez/people-detection-kpqn3/dataset/6

### Preprocessing & Augmentation

From `README.roboflow.txt`:

- **Preprocessing (applied to each image):**
  - Auto-orientation of pixel data (with EXIF-orientation stripping)
  - Resize to `640x640` (Stretch)
- **Augmentation (1 version created per source image):**
  - Salt and pepper noise applied to 5% of pixels

### Dataset Structure & Annotation Format

Inside `CamGuard_Person_Dataset/`:

- `train/`, `valid/`, and `test/` — each split contains `images/` and `labels/` subfolders
- `data.yaml` — dataset configuration mapping class `0` to `Person`
- `README.dataset.txt` — dataset source and license documentation
- `README.roboflow.txt` — export details, preprocessing, and augmentation documentation

Each label `.txt` file uses YOLOv8 format with coordinates normalized from `0` to `1`:

`class_id x_center y_center width height`

For example, a single line from a training label file reads `0 0.51328125 0.5 0.49375 1`, indicating class `0` (`Person`) centered horizontally at `0.513` and vertically at `0.5`, spanning `0.494` of the image width and `1.0` of the image height.

## 7. Model Training Configuration

The YOLOv8 Nano model was trained using Google Colab with GPU acceleration.

| Configuration | Value |
|---|---|
| Model | YOLOv8 Nano |
| Initial Weights | `yolov8n.pt` |
| Training Epochs | 20 |
| Image Size | 640 × 640 |
| Batch Size | 16 |
| Device | NVIDIA Tesla T4 GPU |
| Dataset Format | YOLOv8 |
| Number of Classes | 1 – Person |

The best-performing trained model was saved as `best.pt` and copied into the CamGuard project under `models/`.

### Local Training Script (`train.py`)

While the final model was trained on Google Colab (Tesla T4 GPU), the repository also includes `train.py` configured for local Windows/CPU execution:

- Checks that `CamGuard_Person_Dataset/data.yaml` exists before starting (`FileNotFoundError` if missing)
- Loads pretrained weights from `yolov8n.pt`
- Runs `model.train()` with `epochs=20`, `imgsz=640`, `device="cpu"`, `workers=0` (for Windows compatibility), `save=True`, and `plots=True`
- Saves outputs to `training_results/yolov8n_person_20epochs`

## 8. Model Evaluation Results

The trained model was evaluated using the validation and test datasets.

### Validation Results

| Evaluation Metric | Result |
|---|---:|
| Precision | 85.7% |
| Recall | 78.1% |
| mAP50 | 85.8% |
| mAP50-95 | 53.0% |
| Inference Speed | 2.4 ms/image |

### Test Results

| Evaluation Metric | Result |
|---|---:|
| Precision | 80.3% |
| Recall | 58.8% |
| mAP50 | 69.1% |
| mAP50-95 | 37.6% |
| Inference Speed | 4.4 ms/image |

### Interpretation

The validation results show that the model can identify people with good detection performance. However, the test results are lower, particularly in recall and mAP scores. This indicates that some people may be missed when the model encounters unseen data.

These results demonstrate the importance of evaluating the trained model using data that was not included in training.

## 9. Unseen Image Testing

The trained model was also tested using a newly captured image that was not part of the original dataset.

**Testing Result:**
- Detected Objects: 1 Person
- Confidence Score: 75.05%
- Image Resolution: 640 × 480

The model successfully identified a person and displayed a bounding box around the detected object.

The application was also tested using a live webcam with different people and lighting conditions.

## 10. Installation and Setup

### Requirements

- Python 3.8 or newer
- Webcam or recorded video input
- Required Python packages
- Trained YOLOv8 weights (`models/best.pt`)

### Install Dependencies

Open a terminal inside the CamGuard project folder:

```bash
python -m pip install -r requirements.txt
```

### Model File

Ensure that the trained model exists at:

```text
models/best.pt
```

The application can continue without YOLOv8 if the trained model is unavailable, but person detection will not be enabled.

## 11. How to Run

### Live Webcam

```bash
python main.py
```

### Recorded Video

```bash
python main.py --source sample_input/sample.mp4
```

### Optional Settings

```bash
python main.py --stop-delay 5 --min-area 1000
```

| Option | Description | Default |
|---|---|---|
| `--source` | Webcam index or recorded video path | `0` |
| `--stop-delay` | Seconds without motion before recording stops | `5` |
| `--min-area` | Minimum moving area counted as motion | `1000` |
| `--no-window` | Runs without display windows | Off |

Press **Q** or **ESC** to exit the application.

## 12. Output Files

CamGuard automatically creates output folders when needed.

- **`snapshots/`** – Stores timestamped evidence images.
- **`recordings/`** – Stores videos captured during motion events.
- **`models/`** – Contains the trained YOLOv8 model (`best.pt`).

## 13. Project Structure

```text
CamGuard/
│
├── main.py
├── train.py
├── requirements.txt
├── README.md
├── main.exe
│
├── models/
│   └── best.pt
│
├── snapshots/
│   └── (automatically generated images)
│
├── recordings/
│   └── (automatically generated videos)
│
└── training_results/
    └── (training results, if stored locally)
```

The dataset and Google Colab training files may be stored separately from the main application folder.

## 14. Limitations

- The model is trained to detect people only; it does not classify other object types.
- Person detection does not determine whether someone is authorized or unauthorized.
- Lighting changes, shadows, and camera movement may cause false motion detection.
- The model may miss people in certain poses, distances, or lighting conditions.
- Test performance is lower than validation performance, indicating limitations in generalization.
- Haar Cascade face detection works best with visible, front-facing faces and adequate lighting.
- YOLOv8 inference is performed when motion is detected, so detection depends on the motion detection stage.

## 15. Group Members

- Busa, Flora Elysse L.
- Corvera, Earl Kirby C.
- Montero, Christine Claire P.

**Course:** CSC 126 – Graphics and Visual Computing  
**Project:** CamGuard Final Project

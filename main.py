"""
CamGuard - Motion-Triggered Security Monitor
CSC 126 Computer Vision Midterm Project

What it does:
    Watches a live webcam feed (or a recorded video) and reacts when something moves.
    - Draws boxes around moving objects and labels any detected faces
    - Saves a snapshot image the moment motion starts (evidence capture)
    - Shows a live date and time on the video
    - Records video only while there is movement, and stops automatically
      after a few seconds of inactivity

OpenCV topics used (from the laboratory list):
    a. Image Operations  - grayscale, Gaussian blur, background differencing, drawing overlays
    b. Image Segmentation - binary thresholding + dilation to build a motion mask
    e. Motion and Object Tracking - contours + bounding boxes on moving objects
    c. Haar Cascade Classifier - face detection inside the moving regions

Usage:
    python main.py                      -> live webcam (default camera)
    python main.py --source video.mp4   -> recorded video file
    python main.py --stop-delay 5       -> stop recording after 5 s of no motion

Controls:
    Q or ESC -> quit (closing the window with the X button also works)
"""

import argparse
import os
import pickle
import sys
import time
from datetime import datetime

import cv2
import numpy as np


# Settings (can be changed here or through command-line options)

#FILE & OUTPUTS FOLDER

SNAPSHOT_FOLDER = "snapshots" 
RECORDING_FOLDER = "recordings" 

#PROCESSING & PERFORMANCE SETTINGS

FRAME_WIDTH = 640               # frames are resized to this width for speed
DEFAULT_MIN_AREA = 1000         # ignore moving blobs smaller than this (camera noise)
DEFAULT_STOP_DELAY = 5          # 5 seconds of no motion before recording stops
SNAPSHOT_COOLDOWN = 3           # minimum seconds between two snapshots
THRESHOLD_VALUE = 20            # pixel difference needed to count as movement
BACKGROUND_ALPHA = 0.05         # how fast the background model adapts (0.01 slow - 0.1 fast)
WARMUP_FRAMES = 15              # frames used to learn the empty scene (camera auto-exposure)
FACE_EVERY_N_FRAMES = 3         # run the (slow) face detector only every N frames
MAX_READ_FAILURES = 30          # webcam frames that may fail in a row before stopping

#COLOR CODES
# Standard BGR color codes used by OpenCV to draw bounding boxes, text overlays, and the "REC" dot.

GREEN = (0, 255, 0)
RED = (0, 0, 255)
BLUE = (255, 0, 0)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

# WINDOW NAMES

MAIN_WINDOW = "CamGuard - Security Feed"
MASK_WINDOW = "CamGuard - Motion Mask"



# Helper functions (files, folders, messages)

#PANGITAON ANG EXACT FOLDER IF AHA ANG .exe IS RUNNING, i sure niya ang snapshot and recording
#kay saved right next sa application kesa bisag aha i butang ni PyInstaller.

def get_base_dir():
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))

#I-CHECK IF ANG OUTPUT FOLDER EXIST BA, AND CREATES THEM IF WALA PA. IF DILI PWEDE I BUTANG THERE
#IT REDIRECT NIYA SA BACKUP FOLDER IN USER PROFILE.

def ensure_folder(name):
    path = os.path.join(get_base_dir(), name)
    try:
        os.makedirs(path, exist_ok=True)
        test_file = os.path.join(path, ".write_test")
        with open(test_file, "w") as handle:
            handle.write("ok")
        os.remove(test_file)
        return path
    except OSError:
        fallback = os.path.join(os.path.expanduser("~"), "CamGuard", name)
        os.makedirs(fallback, exist_ok=True)
        print(f"[WARNING] Cannot write next to the program. Using {fallback}")
        return fallback


#MAG POP UP UG WINDOWS ERROR BOX SINCE WAY CONSOLE ANG exe

def show_message(title, text):
    print(f"{title}: {text}")
    if sys.platform.startswith("win"):
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(0, text, title, 0x10)
        except Exception:
            pass

#BASAHON NIYA ANG COMMAND NA GI TYPE SA TERMINAL

def parse_arguments():
    parser = argparse.ArgumentParser(description="CamGuard - Motion-Triggered Security Monitor")
    parser.add_argument("--source", default="0",
                        help="0 for webcam (default) or a path to a video file")
    parser.add_argument("--min-area", type=int, default=DEFAULT_MIN_AREA,
                        help="smallest moving area (in pixels) that counts as motion")
    parser.add_argument("--stop-delay", type=float, default=DEFAULT_STOP_DELAY,
                        help="seconds of no motion before recording stops")
    parser.add_argument("--no-window", action="store_true",
                        help="run without showing windows (useful for testing)")
    return parser.parse_args()

# OPENS WEBCAM OR VIDEO FILE WITH LOW-LAG SETTINGS

def open_source(source):
    if source.isdigit():
        index = int(source)
        capture = None
        if sys.platform.startswith("win"):
            capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if capture is None or not capture.isOpened():
            capture = cv2.VideoCapture(index)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)   # ask the camera for a small picture
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)              # always get the newest frame
        is_live = True
    else:
        capture = cv2.VideoCapture(source)
        is_live = False
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video source '{source}'.\n"
                           "Check that the camera is connected and not used by another app.")
    return capture, is_live



# COMPUTER VISION FUNCTIONS

#I-CONVERT NIYA ANG COLORFUL FRAME INTO GRAYSCALE (since dili kinahanglan ang color sa pag track ug motion)
#GI APPLY POD ANG GAUSSIAN BLUR PARA I SMOOTH ANG RANDOM CAMERA NOISE.

def preprocess(frame):

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (21, 21), 0)
    return gray, blurred

#PANGITAON ANG DIFFERENCE SA BLURRED NA FRAME UG ANG SAVED BG ROOM IMAGE.
#HIMUON UG PURE BLACK & WHITE (threshold) THICKENS WHITE SHAPES (dilation) [cite: 7, 9, 12]

def build_motion_mask(background, current_blur):
    """
    Image Operations + Image Segmentation:
    1. Difference between the current frame and the learned background
       (a running average of recent frames, so slow movement is still seen)
    2. Binary threshold -> white pixels = moving, black = still
    3. Dilation -> fills small holes so one object becomes one blob
    """
    diff = cv2.absdiff(cv2.convertScaleAbs(background), current_blur)
    _, mask = cv2.threshold(diff, THRESHOLD_VALUE, 255, cv2.THRESH_BINARY)
    mask = cv2.dilate(mask, None, iterations=3)
    return mask

#FINDING CONTOURS AND MAG HIMO UG BOXES FOR MOVING OBJECTS.


def find_moving_objects(mask, min_area):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue  # too small, probably camera noise
        boxes.append(cv2.boundingRect(contour))  # (x, y, w, h)
    return boxes

#GAMIT UG HAAR CASCADE PARA PANGITAON ANG HUMAN FACES INSIDE MOVING BOXES ONLY INSTEAD OF
# I SCAN ANG WHOLE IMAGE, WHICH KEEPS THE PROGRAM FAST [cite: 7, 10, 12]

def detect_faces(gray_frame, boxes, face_cascade):
    if face_cascade is None or face_cascade.empty():
        return []
    faces = []
    largest_boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)[:3]
    for (x, y, w, h) in largest_boxes:
        region = gray_frame[y:y + h, x:x + w]
        if region.shape[0] < 40 or region.shape[1] < 40:
            continue
        found = face_cascade.detectMultiScale(region, scaleFactor=1.2,
                                              minNeighbors=5, minSize=(40, 40))
        for (fx, fy, fw, fh) in found:
            faces.append((x + fx, y + fy, fw, fh))  # back to full-frame coordinates
    return faces

#DRAWING, SNAPSHOT, & RECORDING FUNCTIONS

#GA DRAW UG TEXT W/DARK NGA BOX BACKGROUND

def draw_text_with_background(frame, text, position, color=WHITE, scale=0.6):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, 2)
    x, y = position
    cv2.rectangle(frame, (x - 4, y - text_h - 6), (x + text_w + 4, y + baseline), BLACK, -1)
    cv2.putText(frame, text, (x, y), font, scale, color, 2)

#GA OVERLAY UG LIVE DATE AND TIME SA VIDEO

def draw_timestamp(frame):
    now = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    draw_text_with_background(frame, now, (10, frame.shape[0] - 12))

#MAG CAPTURE UG SNAPSHOT SA CURRENT VIDEO WITH ITS CORRESPONDING TIMESTAMPED JPEG FILE SULOD SA SNAPSHOT FOLDER [cite: 7, 12]

def save_snapshot(frame):
    folder = ensure_folder(SNAPSHOT_FOLDER)
    name = datetime.now().strftime("intruder_%Y%m%d_%H%M%S_%f")[:-3] + ".jpg"  # ms keeps names unique
    path = os.path.join(folder, name)
    if cv2.imwrite(path, frame):
        print(f"[SNAPSHOT] Saved {path}")
    else:
        print(f"[ERROR] Could not save snapshot to {path}")
    return path

#MAG START UG RECORD UG VIDEO FOR MOTION EVENTS

def start_recording(frame_size, fps):
    folder = ensure_folder(RECORDING_FOLDER)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for extension, codec in (("mp4", "mp4v"), ("avi", "MJPG")):
        path = os.path.join(folder, f"motion_{stamp}.{extension}")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*codec), fps, frame_size)
        if writer.isOpened():
            print(f"[RECORDING] Started {path}")
            return writer, path
        writer.release()
    print("[ERROR] Could not start the video recorder (no working codec).")
    return None, None


#MAIN PROGRAM


##
def main():

    #MAG OPEN UG VIDEO SOURCE (Webcam or File)

    args = parse_arguments()
    try:
        capture, is_live = open_source(args.source)
    except RuntimeError as error:
        show_message("CamGuard", str(error))
        return

    #I LOAD NIYA ANG FACE DETECTION FILE PARA CamGuard CAN LOOK FOR FACES.

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        print(f"[WARNING] Could not load face cascade from {cascade_path}. Face detection is off.")

    person_model = None
    model_path = os.path.join(get_base_dir(), "models", "best.pt")
    if not os.path.isfile(model_path):
        print(f"[WARNING] YOLO model not found at {model_path}. Person detection is off.")
    else:
        try:
            from ultralytics import YOLO
            person_model = YOLO(model_path)
        except (ImportError, OSError, RuntimeError, TypeError, ValueError,
                EOFError, pickle.UnpicklingError) as error:
            print(f"[WARNING] Could not initialize YOLO model at {model_path}: {error}. "
                  "Person detection is off.")

    source_fps = capture.get(cv2.CAP_PROP_FPS)
    if source_fps is None or source_fps <= 1:
        source_fps = 20.0  # webcams often report 0, so use a safe default
    measured_fps = min(source_fps, 30.0)  # real speed of our loop, updated every frame

    #I-SET UP ANG COUNTERS, TIMERS UG PAG TRACK SA VARIABLES

    background = None         
    writer = None           
    faces = []           
    last_motion_time = 0.0   
    last_snapshot_time = -SNAPSHOT_COOLDOWN  # allows a snapshot at the very first motion
    last_record_try = -10.0   
    motion_events = 0       
    motion_active = False     
    frame_count = 0           
    read_failures = 0        
    last_tick = time.time()

    try:

        #INFINITE LOOK CONTINUOUSLY GRABS 1 PIC FRAME AT A TIME FROM CAM.
        while True:
            ok, frame = capture.read()
            if not ok:
                if is_live:
                    read_failures += 1
                    if read_failures >= MAX_READ_FAILURES:
                        print("[ERROR] Camera stopped sending frames.")
                        break
                    continue
                break  # end of the video file
            read_failures = 0
            frame_count += 1

            # Measure the real processing speed (used for the recording frame rate)

            tick = time.time()
            if tick > last_tick:
                measured_fps = 0.9 * measured_fps + 0.1 * (1.0 / (tick - last_tick))
            last_tick = tick

            # Time used for the no motion countdown:

            now = time.time() if is_live else frame_count / source_fps

            # RESIZE PARA ANG PROGRAM RUNS FASTER

            height, width = frame.shape[:2]
            if width != FRAME_WIDTH:
                frame = cv2.resize(frame, (FRAME_WIDTH, int(height * FRAME_WIDTH / width)),
                                   interpolation=cv2.INTER_AREA)
            frame_size = (frame.shape[1], frame.shape[0])

##

            gray, blurred = preprocess(frame)

            # Learn the empty scene first, then start detecting
            if background is None:
                background = np.float32(blurred)
                continue
            if frame_count <= WARMUP_FRAMES:
                cv2.accumulateWeighted(blurred, background, 0.3)
                continue

            ## Detect motion
            mask = build_motion_mask(background, blurred)
            boxes = find_moving_objects(mask, args.min_area)
            cv2.accumulateWeighted(blurred, background, BACKGROUND_ALPHA)  # slowly adapt

            motion_detected = len(boxes) > 0

            # Draw moving objects
            for (x, y, w, h) in boxes:
                cv2.rectangle(frame, (x, y), (x + w, y + h), GREEN, 2)
                cv2.putText(frame, "MOVING OBJECT", (x, max(y - 8, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN, 2)

            if motion_detected:
                last_motion_time = now

                if person_model is not None:
                    try:
                        results = person_model.predict(frame, classes=[0], verbose=False)
                    except (OSError, RuntimeError, TypeError, ValueError) as error:
                        print(f"[WARNING] YOLO inference failed: {error}. "
                              "Person detection is disabled.")
                        person_model = None
                    else:
                        for result in results:
                            for detection in result.boxes:
                                x1, y1, x2, y2 = (
                                    int(value) for value in detection.xyxy[0].tolist()
                                )
                                confidence = float(detection.conf[0].item())
                                cv2.rectangle(frame, (x1, y1), (x2, y2), BLUE, 2)
                                cv2.putText(
                                    frame,
                                    f"Person {confidence:.2f}",
                                    (x1, max(y1 - 8, 15)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5,
                                    BLUE,
                                    2,
                                )

                # Faces are only searched inside moving boxes, every few frames
                if frame_count % FACE_EVERY_N_FRAMES == 0:
                    faces = detect_faces(gray, boxes, face_cascade)
                for (fx, fy, fw, fh) in faces:
                    cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), BLUE, 2)
                    cv2.putText(frame, "FACE", (fx, max(fy - 8, 15)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, BLUE, 2)

                # New motion event: count it
                if not motion_active:
                    motion_active = True
                    motion_events += 1
                    print(f"[MOTION] Event #{motion_events} started")
            else:
                faces = []

            status = "STATUS: MOTION DETECTED" if motion_detected else "STATUS: Monitoring..."
            draw_text_with_background(frame, status, (10, 25),
                                      RED if motion_detected else GREEN, 0.7)
            draw_text_with_background(frame, f"Events: {motion_events}", (10, 55))
            draw_timestamp(frame)

            # Snapshot at the moment motion is detected
            if motion_detected and (now - last_snapshot_time) > SNAPSHOT_COOLDOWN:
                save_snapshot(frame)
                last_snapshot_time = now

            # Auto-start recording (retry only every 2 s if the recorder fails)
            if motion_detected and writer is None and (time.time() - last_record_try) > 2:
                last_record_try = time.time()
                record_fps = measured_fps if is_live else source_fps
                writer, _ = start_recording(frame_size, max(5.0, min(record_fps, 30.0)))

            if writer is not None:
                cv2.circle(frame, (frame_size[0] - 25, 25), 8, RED, -1)  # red REC dot
                cv2.putText(frame, "REC", (frame_size[0] - 75, 31),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2)
                writer.write(frame)

            # Auto-stop: the event ends after a few seconds without motion
            if motion_active and (now - last_motion_time) > args.stop_delay:
                motion_active = False
                if writer is not None:
                    writer.release()
                    writer = None
                    print(f"[RECORDING] Stopped after {args.stop_delay:g} s of no motion")

            # Show the output windows
            if not args.no_window:
                cv2.imshow(MAIN_WINDOW, frame)
                cv2.imshow(MASK_WINDOW, mask)

                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):  # ESC or Q
                    break
                if cv2.getWindowProperty(MAIN_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break  # window closed with the X button
    finally:
        # Clean up (always runs, even if an error happens)
        if writer is not None:
            writer.release()
        capture.release()
        cv2.destroyAllWindows()
        print("CamGuard stopped.")


if __name__ == "__main__":
    main()

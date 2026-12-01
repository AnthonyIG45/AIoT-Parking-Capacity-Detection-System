import argparse
import sys
import threading
import time

import cv2
import psutil
from ultralytics import YOLO

from stream_server import FrameBuffer, start_server

parser = argparse.ArgumentParser(description="Parking gate vehicle counter")
parser.add_argument("--camera", choices=["usb", "picam"], default="usb",
                    help="usb = webcam, picam = Raspberry Pi Camera Module")
parser.add_argument("--model", default="yolo26n.pt", help="Model file or exported model folder")
parser.add_argument("--port", type=int, default=8000, help="Port for the live view web page")
parser.add_argument("--imgsz", type=int, default=320,
                    help="Inference size; must match the size the NCNN model was exported at")
parser.add_argument("--skip", type=int, default=2,
                    help="Run detection on every Nth frame (1 = every frame)")
args = parser.parse_args()

# Load the YOLO model
model = YOLO(args.model)


def open_camera(kind):
    """Return (read, close) functions for the chosen camera. read() gives (ok, BGR frame)."""
    if kind == "picam":
        from picamera2 import Picamera2  # Only available on Raspberry Pi OS

        picam = Picamera2()
        # picamera2's "RGB888" is laid out in BGR order, which is what OpenCV expects
        picam.configure(picam.create_preview_configuration(
            main={"size": (1280, 720), "format": "RGB888"}))
        picam.start()

        def close():
            picam.stop()
            picam.close()

        return lambda: (True, picam.capture_array()), close

    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(0, backend)
    if not cap.isOpened():
        sys.exit("Error: Could not open the USB camera.")
    # MJPG at 640x480 greatly reduces USB bandwidth and decode cost
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap.read, cap.release


class LatestFrameReader:
    """Grabs frames in a background thread so capture overlaps with inference
    and the main loop always gets the newest frame (no stale buffered frames)."""

    def __init__(self, read):
        self._read = read
        self._lock = threading.Lock()
        self._ret, self._frame = read()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            ret, frame = self._read()
            with self._lock:
                self._ret, self._frame = ret, frame
            if not ret:
                time.sleep(0.01)

    def read(self):
        with self._lock:
            return self._ret, self._frame

    def stop(self):
        self._running = False
        self._thread.join(timeout=1.0)


TARGET_FPS = 15
FRAME_INTERVAL = 1.0 / TARGET_FPS

process = psutil.Process()

# --- Gate & Line Setup ---
last_counted = {}            # Track ID -> last direction counted ("in" or "out")
previous_y_positions = {}    # Stores the last known Y position for each track ID

entrance_count = 0
exit_count = 0

LINE_Y = 400        # Horizontal tripwire (top -> bottom = Entrance, bottom -> top = Exit)

frame_buffer = FrameBuffer()
server = start_server(frame_buffer, args.port)
raw_read, close_raw_camera = open_camera(args.camera)
reader = LatestFrameReader(raw_read)
read_frame = reader.read


def close_camera():
    reader.stop()
    close_raw_camera()


print(f"Live view running on port {args.port}. Press Ctrl+C to stop.")

fps = 0.0
last_frame_time = None
frame_index = 0
last_results = None

try:
    while True:
        start_time = time.time()
        if last_frame_time is not None:
            fps = 1.0 / max(start_time - last_frame_time, 1e-6)
        last_frame_time = start_time

        ret, frame = read_frame()
        if not ret:
            print("Error: Failed to capture image from camera.")
            break

        frame = cv2.resize(frame, (640, 640))

        # Run detection/tracking only every Nth frame; other frames reuse the last boxes
        run_detection = last_results is None or frame_index % args.skip == 0
        frame_index += 1

        if run_detection:
            last_results = model.track(frame, persist=True, imgsz=args.imgsz,
                                       classes=[2, 3, 5, 7], verbose=False)
        results = last_results
        annotated_frame = results[0].plot(img=frame)

        # --- Draw the Boundary Lines ---
        # Horizontal tripwire gate (Red)
        cv2.line(annotated_frame, (0, LINE_Y), (640, LINE_Y), (0, 0, 255), 2)

        # Only update counts on frames where detection actually ran
        if run_detection and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().numpy()

            for box, track_id in zip(boxes, track_ids):
                x1, y1, x2, y2 = box
                center_x = int((x1 + x2) / 2)
                center_y = int((y1 + y2) / 2)

                if track_id in previous_y_positions:
                    prev_y = previous_y_positions[track_id]

                    if prev_y <= LINE_Y and center_y > LINE_Y:
                        # Top -> bottom = Entrance (ignore repeats in the same direction)
                        if last_counted.get(track_id) != "in":
                            entrance_count += 1
                            last_counted[track_id] = "in"
                    elif prev_y >= LINE_Y and center_y < LINE_Y:
                        # Bottom -> top = Exit (ignore repeats in the same direction)
                        if last_counted.get(track_id) != "out":
                            exit_count += 1
                            last_counted[track_id] = "out"

                # Update previous Y position
                previous_y_positions[track_id] = center_y

        # Display resource stats and separate counts
        cpu_usage = process.cpu_percent(interval=None) / psutil.cpu_count()
        ram_usage_mb = process.memory_info().rss / (1024 * 1024)

        cv2.putText(annotated_frame, f"CPU: {cpu_usage:.1f}%", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"RAM: {ram_usage_mb:.1f} MB", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Entrances: {entrance_count}", (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(annotated_frame, f"Exits: {exit_count}", (20, 145),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
        cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (20, 180),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Send the frame to live viewers (kept in memory, never written to disk)
        encoded, jpeg = cv2.imencode(".jpg", annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if encoded:
            frame_buffer.update(jpeg.tobytes())

        elapsed_time = time.time() - start_time
        if elapsed_time < FRAME_INTERVAL:
            time.sleep(FRAME_INTERVAL - elapsed_time)

except KeyboardInterrupt:
    pass

finally:
    close_camera()
    server.shutdown()
    print(f"Session ended. Total Entrances: {entrance_count} | Total Exits: {exit_count}")

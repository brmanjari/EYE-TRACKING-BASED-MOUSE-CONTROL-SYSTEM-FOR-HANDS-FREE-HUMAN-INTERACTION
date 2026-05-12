import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import speech_recognition as sr
import threading
import time
import ctypes
import queue
from collections import deque
from scipy.spatial import distance as dist
from scipy.interpolate import RBFInterpolator
from pynput.mouse import Button, Controller

pyautogui.FAILSAFE = False  
# -------------------- Configuration --------------------
SCREEN_W, SCREEN_H = pyautogui.size()

# Blink detection
EAR_THRESHOLD = 0.21          # baseline (dynamic adjustment applied)
EAR_CONSEC_FRAMES = 2
LONG_BLINK_DURATION = 1.0     # seconds
DUAL_BLINK_HOLD = 1.0         # seconds for scroll mode toggle

# Smoothing (1€ filter parameters)
MIN_CUTOFF = 0.05              # MUCH lower = much smoother
BETA = 0.005                   # Lower = less jitter during follow

# Camera
CAMERA_ID = 0
FRAME_W, FRAME_H = 640, 480

# Calibration: 3x3 grid
MARGIN = 100
GRID_COLS = 3
GRID_ROWS = 3

# Voice commands
VOICE_ACTIVATE = "voice mode activate"
VOICE_DEACTIVATE = "voice mode deactivate"

# -------------------- MediaPipe Setup --------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Landmark indices
LEFT_IRIS = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]
LEFT_EYE = [33, 160, 158, 133, 153, 144]       # EAR calculation
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
# Eye corners for relative normalisation (inner, outer)
LEFT_EYE_CORNERS = (133, 33)    # inner, outer
RIGHT_EYE_CORNERS = (362, 263)  # inner, outer

def set_cursor(mode):
    """Change mouse cursor appearance. No-op on Linux (Windows-only API not available)."""
    import platform
    if platform.system() == "Windows":
        if mode == "scroll":
            ctypes.windll.user32.SetCursor(
                ctypes.windll.user32.LoadCursorW(0, 32646)  # scroll/move icon
            )
        else:
            ctypes.windll.user32.SetCursor(
                ctypes.windll.user32.LoadCursorW(0, 32512)  # normal arrow
            )
    # On Linux/macOS: cursor change not supported via ctypes; mode is shown in OSD overlay

# -------------------- 1€ Filter Implementation --------------------
class OneEuroFilter:
    """Adaptive low-pass filter for responsive smoothing."""
    def __init__(self, t0, x0, dx0=0.0, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = x0
        self.dx_prev = dx0
        self.t_prev = t0

    def __call__(self, t, x):
        if t - self.t_prev > 1.0:
            # Reset if too much time passed
            self.x_prev = x
            self.t_prev = t
            return x
        dt = t - self.t_prev
        if dt <= 0:
            return self.x_prev
        dx = (x - self.x_prev) / dt
        edx = self._alpha(dt, self.d_cutoff) * self.dx_prev + (1 - self._alpha(dt, self.d_cutoff)) * dx
        cutoff = self.min_cutoff + self.beta * abs(edx)
        alpha = self._alpha(dt, cutoff)
        x_hat = alpha * self.x_prev + (1 - alpha) * x
        self.x_prev = x_hat
        self.dx_prev = edx
        self.t_prev = t
        return x_hat

    def _alpha(self, dt, cutoff):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + dt / tau)

# -------------------- Helper Functions --------------------
def eye_aspect_ratio(eye_points):
    v1 = dist.euclidean(eye_points[1], eye_points[5])
    v2 = dist.euclidean(eye_points[2], eye_points[4])
    h = dist.euclidean(eye_points[0], eye_points[3])
    return (v1 + v2) / (2.0 * h)

def get_gaze_vector(landmarks):
    """
    Compute gaze direction relative to Landmark 168 (top of nose bridge).
    This point is highly stable and centrally located.
    """
    # Average iris centre across BOTH eyes
    iris_x = (np.mean([landmarks[i].x for i in LEFT_IRIS]) + 
              np.mean([landmarks[i].x for i in RIGHT_IRIS])) / 2.0
    iris_y = (np.mean([landmarks[i].y for i in LEFT_IRIS]) + 
              np.mean([landmarks[i].y for i in RIGHT_IRIS])) / 2.0

    # Reference point: Landmark 168 (nose bridge)
    ref_x = landmarks[168].x
    ref_y = landmarks[168].y

    # Normalise by a smaller span (inner corners) to amplify the signal
    # Landmark 133 and 362 are inner eye corners
    eye_span = max(abs(landmarks[133].x - landmarks[362].x), 1e-6)

    # Gaze vector with a Gain multiplier (3.0) to ensure we reach screen edges
    gaze_x = (iris_x - ref_x) / eye_span * 3.0
    gaze_y = (iris_y - ref_y) / eye_span * 3.0
    
    return gaze_x, gaze_y

def apply_clahe(frame):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l_eq = clahe.apply(l)
    lab_eq = cv2.merge((l_eq, a, b))
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)

# -------------------- Calibration with RBF --------------------
class Calibrator:
    def __init__(self):
        self.calib_data = []          # (screen_x, screen_y, norm_x, norm_y)
        self.rbf_x = None
        self.rbf_y = None

    def add_point(self, screen_pt, norm_pt):
        self.calib_data.append((screen_pt[0], screen_pt[1], norm_pt[0], norm_pt[1]))

    def compute_mapping(self):
        if len(self.calib_data) < 5:
            return False
        src = np.array([[nx, ny] for (_, _, nx, ny) in self.calib_data])
        dst_x = np.array([sx for (sx, _, _, _) in self.calib_data])
        dst_y = np.array([sy for (_, sy, _, _) in self.calib_data])
        # Using linear kernel for RBF - more stable for small gaze intervals
        self.rbf_x = RBFInterpolator(src, dst_x, kernel='linear')
        self.rbf_y = RBFInterpolator(src, dst_y, kernel='linear')
        return True

    def map_to_screen(self, norm_pt):
        if self.rbf_x is not None:
            try:
                # Use [0] to extract scalar — avoids NumPy deprecation warning
                x = float(self.rbf_x(np.array([norm_pt]))[0])
                y = float(self.rbf_y(np.array([norm_pt]))[0])
                return (int(np.clip(x, 0, SCREEN_W-1)), int(np.clip(y, 0, SCREEN_H-1)))
            except:
                pass
        # Fallback: min-max normalisation
        if len(self.calib_data) >= 2:
            nx_vals = [d[2] for d in self.calib_data]
            ny_vals = [d[3] for d in self.calib_data]
            min_nx, max_nx = min(nx_vals), max(nx_vals)
            min_ny, max_ny = min(ny_vals), max(ny_vals)
            if max_nx - min_nx > 0.001 and max_ny - min_ny > 0.001:
                x = int((norm_pt[0] - min_nx) / (max_nx - min_nx) * SCREEN_W)
                y = int((norm_pt[1] - min_ny) / (max_ny - min_ny) * SCREEN_H)
                return (np.clip(x, 0, SCREEN_W-1), np.clip(y, 0, SCREEN_H-1))
        # Ultimate fallback
        return (SCREEN_W//2, SCREEN_H//2)

# -------------------- Voice Command Thread --------------------
def voice_command_listener(command_queue, stop_event):
    recognizer = sr.Recognizer()
    mic = sr.Microphone()
    voice_active = False

    with mic as source:
        recognizer.adjust_for_ambient_noise(source, duration=1)

    while not stop_event.is_set():
        try:
            with mic as source:
                audio = recognizer.listen(source, timeout=1, phrase_time_limit=3)
            text = recognizer.recognize_google(audio).lower()
            print(f"[Voice] Heard: {text}")

            if VOICE_ACTIVATE in text and not voice_active:
                voice_active = True
                command_queue.put(("voice_mode", True))
                print("[Voice] Voice mode ACTIVATED")
            elif VOICE_DEACTIVATE in text and voice_active:
                voice_active = False
                command_queue.put(("voice_mode", False))
                print("[Voice] Voice mode DEACTIVATED")
            elif voice_active:
                if "click" in text or "left click" in text:
                    command_queue.put(("click", "left"))
                elif "right click" in text:
                    command_queue.put(("click", "right"))
                elif "scroll mode" in text:
                    command_queue.put(("scroll_mode", None))
                elif "scroll up" in text:
                    command_queue.put(("scroll", "up"))
                elif "scroll down" in text:
                    command_queue.put(("scroll", "down"))
                elif "scroll left" in text:
                    command_queue.put(("scroll", "left"))
                elif "scroll right" in text:
                    command_queue.put(("scroll", "right"))
                elif "drag" in text:
                    command_queue.put(("drag", None))
        except sr.WaitTimeoutError:
            pass
        except sr.UnknownValueError:
            pass
        except Exception as e:
            print(f"[Voice] Error: {e}")

# -------------------- Main Controller --------------------
class EyeCursorController:
    def __init__(self):
        self.cap = cv2.VideoCapture(CAMERA_ID)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

        self.mouse = Controller()
        self.calibrator = Calibrator()

        # 1€ filters (initialised later with current mouse position)
        self.filter_x = None
        self.filter_y = None

        # Blink state
        self.left_ear_history = deque(maxlen=EAR_CONSEC_FRAMES)
        self.right_ear_history = deque(maxlen=EAR_CONSEC_FRAMES)
        self.left_blink_start = None
        self.right_blink_start = None
        self.dual_blink_start = None
        self.left_long_triggered = False

        # Modes
        self.scroll_mode = False
        self.drag_mode = False
        self.voice_active = False
        self.paused = False

        # Voice thread
        self.cmd_queue = queue.Queue()
        self.stop_voice_event = threading.Event()
        self.voice_thread = threading.Thread(target=voice_command_listener,
                                             args=(self.cmd_queue, self.stop_voice_event))
        self.voice_thread.daemon = True
        self.voice_thread.start()

        # Dynamic EAR threshold
        self.dynamic_ear_threshold = EAR_THRESHOLD
        self.calib_ear_frames = 0

    def process_frame(self, frame):
        frame = apply_clahe(frame)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return None, None, None, None, None

        landmarks = results.multi_face_landmarks[0].landmark
        h, w = frame.shape[:2]

        # Gaze vector: iris displacement from face midpoint, normalised by eye span
        # Range ≈ ±0.20 — much wider signal than old within-eye projection (±0.02)
        avg_iris = get_gaze_vector(landmarks)

        # For visualisation: absolute pixel positions
        left_abs = (int(np.mean([landmarks[i].x for i in LEFT_IRIS]) * w),
                    int(np.mean([landmarks[i].y for i in LEFT_IRIS]) * h))
        right_abs = (int(np.mean([landmarks[i].x for i in RIGHT_IRIS]) * w),
                     int(np.mean([landmarks[i].y for i in RIGHT_IRIS]) * h))

        # EAR calculation
        def get_eye_points(indices):
            pts = []
            for i in indices:
                x = int(landmarks[i].x * w)
                y = int(landmarks[i].y * h)
                pts.append((x, y))
            return pts
        left_ear = eye_aspect_ratio(get_eye_points(LEFT_EYE))
        right_ear = eye_aspect_ratio(get_eye_points(RIGHT_EYE))

        return avg_iris, left_abs, right_abs, left_ear, right_ear

    def handle_blinks(self, left_ear, right_ear, current_time):
        self.left_ear_history.append(left_ear)
        self.right_ear_history.append(right_ear)

        left_closed = (np.mean(self.left_ear_history) < self.dynamic_ear_threshold)
        right_closed = (np.mean(self.right_ear_history) < self.dynamic_ear_threshold)

        # Left blink
        if left_closed and not right_closed:
            if self.left_blink_start is None:
                self.left_blink_start = current_time
            else:
                duration = current_time - self.left_blink_start
                if duration >= LONG_BLINK_DURATION and not self.left_long_triggered:
                    self.drag_mode = not self.drag_mode
                    print(f"[Drag] Mode {'ON' if self.drag_mode else 'OFF'}")
                    self.left_long_triggered = True
                    if self.drag_mode:
                        self.mouse.press(Button.left)
                    else:
                        self.mouse.release(Button.left)
        else:
            if self.left_blink_start is not None:
                duration = current_time - self.left_blink_start
                if duration < LONG_BLINK_DURATION and not self.left_long_triggered:
                    if not self.drag_mode:
                        self.mouse.click(Button.left, 1)
                        print("[Click] Left")
                self.left_blink_start = None
                self.left_long_triggered = False

        # Right blink (short -> right click)
        if right_closed and not left_closed:
            if self.right_blink_start is None:
                self.right_blink_start = current_time
        else:
            if self.right_blink_start is not None:
                duration = current_time - self.right_blink_start
                if duration < LONG_BLINK_DURATION:
                    self.mouse.click(Button.right, 1)
                    print("[Click] Right")
                self.right_blink_start = None

        # Dual blink (both eyes closed)
        if left_closed and right_closed:
            if self.dual_blink_start is None:
                self.dual_blink_start = current_time
            else:
                if current_time - self.dual_blink_start >= DUAL_BLINK_HOLD:
                    self.scroll_mode = not self.scroll_mode
                    print(f"[Scroll] Mode {'ON' if self.scroll_mode else 'OFF'}")
                    if self.scroll_mode:
                        set_cursor("scroll")
                    else:
                        set_cursor("normal")
                    self.dual_blink_start = None  # prevent re-trigger
        else:
            self.dual_blink_start = None

        return left_closed, right_closed

    def process_voice_commands(self):
        while not self.cmd_queue.empty():
            cmd, arg = self.cmd_queue.get_nowait()
            if cmd == "voice_mode":
                self.voice_active = arg
            elif self.voice_active:
                if cmd == "click":
                    if arg == "left":
                        self.mouse.click(Button.left, 1)
                    elif arg == "right":
                        self.mouse.click(Button.right, 1)
                elif cmd == "scroll_mode":
                    self.scroll_mode = not self.scroll_mode
                    print(f"[Voice] Scroll mode {'ON' if self.scroll_mode else 'OFF'}")
                    if self.scroll_mode:
                        set_cursor("scroll")
                    else:
                        set_cursor("normal")
                elif cmd == "scroll":
                    if arg == "up":
                        self.mouse.scroll(0, 3)
                    elif arg == "down":
                        self.mouse.scroll(0, -3)
                    elif arg == "left":
                        self.mouse.scroll(-3, 0)
                    elif arg == "right":
                        self.mouse.scroll(3, 0)
                elif cmd == "drag":
                    self.drag_mode = not self.drag_mode
                    if self.drag_mode:
                        self.mouse.press(Button.left)
                    else:
                        self.mouse.release(Button.left)

    def generate_calibration_points(self):
        """Returns list of (x, y) screen coordinates for 3x3 grid."""
        points = []
        step_x = (SCREEN_W - 2 * MARGIN) // (GRID_COLS - 1)
        step_y = (SCREEN_H - 2 * MARGIN) // (GRID_ROWS - 1)
        for row in range(GRID_ROWS):
            for col in range(GRID_COLS):
                x = MARGIN + col * step_x
                y = MARGIN + row * step_y
                points.append((x, y))
        return points

    def run_calibration(self):
        """Interactive 9-point calibration with averaged gaze samples."""
        print("\n=== Starting 9-Point Calibration ===")
        print("MOVE ONLY YOUR EYES (not your head) to each green dot, then press SPACE.")
        print("Each point averages 20 frames for a stable reading.")
        calib_points = self.generate_calibration_points()

        cv2.namedWindow("Calibration", cv2.WINDOW_NORMAL)
        cv2.setWindowProperty("Calibration", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

        for idx, (sx, sy) in enumerate(calib_points):
            calib_img = np.zeros((SCREEN_H, SCREEN_W, 3), dtype=np.uint8)
            cv2.circle(calib_img, (sx, sy), 25, (0, 255, 0), -1)
            cv2.circle(calib_img, (sx, sy), 6, (255, 255, 255), -1)  # white center dot
            cv2.putText(calib_img,
                        f"Point {idx+1}/{len(calib_points)}  |  Move EYES to dot, press SPACE",
                        (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.putText(calib_img,
                        "Keep your HEAD STILL — only move your EYES",
                        (50, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
            cv2.imshow("Calibration", calib_img)
            cv2.waitKey(1)

            while True:
                ret, frame = self.cap.read()
                if not ret:
                    continue
                frame = cv2.flip(frame, 1)
                result = self.process_frame(frame)
                if result[0] is not None:
                    avg_iris, _, _, _, _ = result
                    disp = calib_img.copy()
                    # Show live gaze vector so user can see signal is varying
                    cv2.putText(disp,
                                f"Gaze vector: ({avg_iris[0]:.4f}, {avg_iris[1]:.4f})",
                                (50, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                    cv2.putText(disp,
                                "Press SPACE when looking directly at the dot",
                                (50, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
                    cv2.imshow("Calibration", disp)
                key = cv2.waitKey(1) & 0xFF
                if key == ord(' ') and result[0] is not None:
                    # Average 20 consecutive frames for a stable calibration sample
                    samples = [avg_iris]
                    for _ in range(19):
                        ret2, frm2 = self.cap.read()
                        if ret2:
                            frm2 = cv2.flip(frm2, 1)
                            r2 = self.process_frame(frm2)
                            if r2[0] is not None:
                                samples.append(r2[0])
                    stable = (float(np.mean([s[0] for s in samples])),
                              float(np.mean([s[1] for s in samples])))
                    self.calibrator.add_point((sx, sy), stable)
                    print(f"  Point {idx+1}: screen({sx},{sy}) "
                          f"-> gaze({stable[0]:.4f},{stable[1]:.4f})  [{len(samples)} samples]")
                    break
                elif key == ord('q'):
                    break

        cv2.destroyWindow("Calibration")
        if self.calibrator.compute_mapping():
            print("Calibration successful. RBF mapping computed.")
        else:
            print("Calibration incomplete; using fallback linear mapping.")
        time.sleep(1)

    def init_filters(self):
        """Initialise 1€ filters with current mouse position."""
        
        mouse_x, mouse_y = pyautogui.position()
        t = time.time()
        self.filter_x = OneEuroFilter(t, mouse_x, min_cutoff=MIN_CUTOFF, beta=BETA)
        self.filter_y = OneEuroFilter(t, mouse_y, min_cutoff=MIN_CUTOFF, beta=BETA)

    def run(self):
        print("Eye-Controlled Cursor. Press 'q' to quit, 'c' to recalibrate, 'p' to pause.")
        self.run_calibration()
        self.init_filters()

        warmup_frames = 30

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)

            result = self.process_frame(frame)
            if result[0] is None:
                cv2.imshow("Eye Cursor", frame)
                cv2.setWindowProperty("Eye Cursor", cv2.WND_PROP_TOPMOST, 1)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                continue

            avg_iris, left_abs, right_abs, left_ear, right_ear = result
            current_time = time.time()

            # Dynamic EAR threshold during warmup
            if self.calib_ear_frames < warmup_frames:
                self.dynamic_ear_threshold = 0.85 * min(left_ear, right_ear)
                self.calib_ear_frames += 1

            # Process blinks
            left_closed, right_closed = self.handle_blinks(left_ear, right_ear, current_time)

            # Process voice commands
            self.process_voice_commands()

            # Cursor movement
            if not self.paused:
                screen_x, screen_y = self.calibrator.map_to_screen(avg_iris)
                
                if not hasattr(self, "smooth_buffer"):
                    self.smooth_buffer = deque(maxlen=15) # Double depth for smoothness
                self.smooth_buffer.append((screen_x, screen_y))
                screen_x = int(np.mean([p[0] for p in self.smooth_buffer]))
                screen_y = int(np.mean([p[1] for p in self.smooth_buffer]))
                # Apply 1€ filter
                smooth_x = self.filter_x(current_time, screen_x)
                smooth_y = self.filter_y(current_time, screen_y)

                if self.scroll_mode:
                    # Dead zone to prevent jitter scrolling
                    dead_zone = 80
                    dx = smooth_x - SCREEN_W//2
                    dy = smooth_y - SCREEN_H//2
                    if abs(dx) > dead_zone:
                        self.mouse.scroll(1 if dx > 0 else -1, 0)
                    if abs(dy) > dead_zone:
                        self.mouse.scroll(0, -1 if dy > 0 else 1)
                else:
                    self.mouse.position = (smooth_x, smooth_y)

            # Visualisation
            cv2.putText(frame, f"EAR L: {left_ear:.2f} R: {right_ear:.2f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
            cv2.putText(frame, f"Scroll: {'ON' if self.scroll_mode else 'OFF'}  Drag: {'ON' if self.drag_mode else 'OFF'}",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
            cv2.putText(frame, f"Voice: {'ON' if self.voice_active else 'OFF'}",
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)

            # Draw iris centres
            cv2.circle(frame, left_abs, 3, (0,0,255), -1)
            cv2.circle(frame, right_abs, 3, (0,0,255), -1)

            cv2.imshow("Eye Cursor", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                self.run_calibration()
                self.init_filters()
            elif key == ord('p'):
                self.paused = not self.paused
                print(f"Paused: {self.paused}")

        # Cleanup
        self.stop_voice_event.set()
        self.voice_thread.join(timeout=1)
        self.cap.release()
        cv2.destroyAllWindows()
        if self.drag_mode:
            self.mouse.release(Button.left)

# -------------------- Entry Point --------------------
if __name__ == "__main__":
    controller = EyeCursorController()
    controller.run()
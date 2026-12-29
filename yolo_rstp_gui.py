"""
Local RTSP Object Detection Desktop App
Stack: CustomTkinter + OpenCV + Ultralytics YOLO26
"""

from __future__ import annotations

import csv
import os
import platform
import queue
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import customtkinter as ctk
from PIL import Image
from ultralytics import YOLO

# Use TCP + short timeouts so stalled RTSP packets don't hang FFmpeg forever.
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|stimeout;5000000|rw_timeout;5000000",
)

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class LatestFrameGrabber:
    """Dedicated reader thread that continuously discards stale RTSP/webcam frames."""

    def __init__(self, source: int | str, backend: int) -> None:
        self.cap = cv2.VideoCapture(source, backend)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._lock = threading.Lock()
        self._frame = None
        self._ok = False
        self._running = self.cap.isOpened()
        self._thread: Optional[threading.Thread] = None

        if self._running:
            self._thread = threading.Thread(target=self._reader_loop, daemon=True)
            self._thread.start()

    def is_opened(self) -> bool:
        return self._running

    def _reader_loop(self) -> None:
        while self._running:
            ok, frame = self.cap.read()
            with self._lock:
                self._ok = ok
                if ok and frame is not None:
                    self._frame = frame
            if not ok:
                time.sleep(0.05)

    def read(self):
        with self._lock:
            if not self._ok or self._frame is None:
                return False, None
            return True, self._frame.copy()

    def release(self) -> None:
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self.cap.release()


class DetectionApp(ctk.CTk):
    """Modern desktop GUI for local RTSP YOLO object detection and logging."""

    MAX_LOG_LINES = 300

    def __init__(self) -> None:
        super().__init__()
        self.title("YOLO26 RTSP Object Detector")
        self.geometry("1180x720")
        self.minsize(960, 620)

        # Runtime state
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._frame_queue: queue.Queue[Image.Image] = queue.Queue(maxsize=1)
        self._log_queue: queue.Queue[str] = queue.Queue(maxsize=200)
        self._status_queue: queue.Queue[tuple[str, str]] = queue.Queue(maxsize=20)
        self._current_ctk_image: Optional[ctk.CTkImage] = None

        # Cache loaded models so switching Start/Stop doesn't reload weights
        self._model_cache: Dict[str, YOLO] = {}

        self.logs_dir = Path("logs")
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self._active_csv_path: Optional[Path] = None

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._poll_queues()

    # ------------------------------------------------------------------
    # UI Layout
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        sidebar = ctk.CTkFrame(self, width=290, corner_radius=0)
        sidebar.grid(row=0, column=0, sticky="nsew", padx=(0, 8), pady=0)
        sidebar.grid_propagate(False)

        ctk.CTkLabel(
            sidebar,
            text="RTSP Detector",
            font=ctk.CTkFont(size=22, weight="bold"),
        ).pack(anchor="w", padx=18, pady=(20, 4))

        ctk.CTkLabel(
            sidebar,
            text="Local YOLO26 Stream & Log",
            font=ctk.CTkFont(size=12),
            text_color="gray70",
        ).pack(anchor="w", padx=18, pady=(0, 18))

        ctk.CTkLabel(sidebar, text="RTSP URL (or 0 for webcam):").pack(anchor="w", padx=18)
        self.rtsp_entry = ctk.CTkEntry(
            sidebar,
            placeholder_text="rtsp://user:pass@192.168.1.10:554/stream1",
        )
        self.rtsp_entry.pack(fill="x", padx=18, pady=(4, 12))
        self.rtsp_entry.insert(0, "0")

        ctk.CTkLabel(sidebar, text="YOLO Model:").pack(anchor="w", padx=18)
        self.model_menu = ctk.CTkOptionMenu(
            sidebar,
            values=["yolo26n.pt", "yolo26s.pt", "yolo26m.pt"],
        )
        self.model_menu.pack(fill="x", padx=18, pady=(4, 12))

        ctk.CTkLabel(sidebar, text="Target Classes (comma-separated or 'all'):").pack(
            anchor="w", padx=18
        )
        self.classes_entry = ctk.CTkEntry(sidebar, placeholder_text="person, car")
        self.classes_entry.pack(fill="x", padx=18, pady=(4, 12))
        self.classes_entry.insert(0, "person, car")

        self.conf_label = ctk.CTkLabel(sidebar, text="Confidence Threshold: 0.45")
        self.conf_label.pack(anchor="w", padx=18)
        self.conf_slider = ctk.CTkSlider(
            sidebar,
            from_=0.10,
            to=0.95,
            number_of_steps=85,
            command=lambda v: self.conf_label.configure(text=f"Confidence Threshold: {v:.2f}"),
        )
        self.conf_slider.set(0.45)
        self.conf_slider.pack(fill="x", padx=18, pady=(4, 18))

        self.start_btn = ctk.CTkButton(
            sidebar,
            text="Start Detection",
            height=38,
            command=self._start_stream,
        )
        self.start_btn.pack(fill="x", padx=18, pady=(0, 8))

        self.stop_btn = ctk.CTkButton(
            sidebar,
            text="Stop",
            height=36,
            fg_color="#8B2E2E",
            hover_color="#A83A3A",
            state="disabled",
            command=self._stop_stream,
        )
        self.stop_btn.pack(fill="x", padx=18, pady=(0, 8))

        self.open_logs_btn = ctk.CTkButton(
            sidebar,
            text="Open Logs Folder",
            height=34,
            fg_color="gray28",
            hover_color="gray36",
            command=self._open_logs_folder,
        )
        self.open_logs_btn.pack(fill="x", padx=18, pady=(4, 16))

        self.status_label = ctk.CTkLabel(
            sidebar,
            text="Status: Idle",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#9CA3AF",
            wraplength=250,
            justify="left",
        )
        self.status_label.pack(anchor="w", padx=18, pady=(4, 0))

        self.csv_label = ctk.CTkLabel(
            sidebar,
            text="CSV: None",
            font=ctk.CTkFont(size=11),
            text_color="gray65",
            wraplength=250,
            justify="left",
        )
        self.csv_label.pack(anchor="w", padx=18, pady=(6, 0))

        right_pane = ctk.CTkFrame(self, fg_color="transparent")
        right_pane.grid(row=0, column=1, sticky="nsew", padx=(0, 12), pady=12)
        right_pane.grid_rowconfigure(0, weight=3)
        right_pane.grid_rowconfigure(1, weight=1)
        right_pane.grid_columnconfigure(0, weight=1)

        self.video_frame = ctk.CTkFrame(right_pane, corner_radius=10)
        self.video_frame.grid(row=0, column=0, sticky="nsew", pady=(0, 10))
        self.video_label = ctk.CTkLabel(
            self.video_frame,
            text="Live RTSP preview will appear here",
            text_color="gray65",
            font=ctk.CTkFont(size=14),
        )
        self.video_label.pack(expand=True, fill="both", padx=8, pady=8)

        log_frame = ctk.CTkFrame(right_pane, corner_radius=10)
        log_frame.grid(row=1, column=0, sticky="nsew")
        ctk.CTkLabel(
            log_frame,
            text="Detection Log",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).pack(anchor="w", padx=12, pady=(8, 2))

        self.log_box = ctk.CTkTextbox(
            log_frame,
            height=150,
            font=ctk.CTkFont(family="Consolas", size=12),
            state="disabled",
        )
        self.log_box.pack(fill="both", expand=True, padx=10, pady=(2, 10))

    # ------------------------------------------------------------------
    # Stream Lifecycle
    # ------------------------------------------------------------------

    def _start_stream(self) -> None:
        if self._worker and self._worker.is_alive():
            return

        source_raw = self.rtsp_entry.get().strip()
        if not source_raw:
            self._set_status("Status: Enter an RTSP URL or 0", "#F87171")
            return

        model_name = self.model_menu.get()
        classes_raw = self.classes_entry.get().strip()
        conf_thresh = float(self.conf_slider.get())

        ts_slug = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._active_csv_path = self.logs_dir / f"detections_{ts_slug}.csv"
        self.csv_label.configure(text=f"CSV: {self._active_csv_path.name}")

        self._stop_event.clear()
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self._set_status(f"Status: Loading {model_name}...", "#60A5FA")

        self._worker = threading.Thread(
            target=self._detection_worker,
            args=(source_raw, model_name, classes_raw, conf_thresh, self._active_csv_path),
            daemon=True,
        )
        self._worker.start()

    def _stop_stream(self) -> None:
        self._stop_event.set()
        self.stop_btn.configure(state="disabled")
        self._set_status("Status: Stopping...", "#FBBF24")

    def _open_logs_folder(self) -> None:
        path = str(self.logs_dir.resolve())
        system = platform.system().lower()
        try:
            if system == "windows":
                os.startfile(path)  # type: ignore[attr-defined]
            elif system == "darwin":
                subprocess.Popen(["open", path])
            else:
                subprocess.Popen(["xdg-open", path])
        except Exception as exc:
            self._append_log(f"[WARN] Could not open folder: {exc}")

    # ------------------------------------------------------------------
    # Background Worker
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_classes(model: YOLO, classes_raw: str) -> Optional[List[int]]:
        if not classes_raw or classes_raw.lower() == "all":
            return None
        names_map: Dict[int, str] = model.names
        name_to_id = {v.lower(): k for k, v in names_map.items()}
        selected: List[int] = []
        for token in [t.strip() for t in classes_raw.split(",") if t.strip()]:
            if token.isdigit() and int(token) in names_map:
                selected.append(int(token))
            elif token.lower() in name_to_id:
                selected.append(name_to_id[token.lower()])
        return sorted(set(selected)) if selected else None

    def _put_latest_frame(self, pil_img: Image.Image) -> None:
        """Drop any unrendered frame and insert the newest one safely."""
        while True:
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                break
        try:
            self._frame_queue.put_nowait(pil_img)
        except queue.Full:
            pass

    def _detection_worker(
        self,
        source_raw: str,
        model_name: str,
        classes_raw: str,
        conf_thresh: float,
        csv_path: Path,
    ) -> None:
        try:
            if model_name not in self._model_cache:
                self._model_cache[model_name] = YOLO(model_name)
            model = self._model_cache[model_name]
        except Exception as exc:
            self._push_status(f"Status: Model error: {exc}", "#F87171")
            self._stop_event.set()
            return

        class_ids = self._resolve_classes(model, classes_raw)
        source = int(source_raw) if source_raw.isdigit() else source_raw
        backend = cv2.CAP_ANY if isinstance(source, int) else cv2.CAP_FFMPEG

        self._push_status(f"Status: Connecting to {source_raw}...", "#60A5FA")
        grabber = LatestFrameGrabber(source, backend)
        if not grabber.is_opened():
            self._push_status("Status: Failed to open camera/RTSP stream", "#F87171")
            self._stop_event.set()
            return

        self._push_status("Status: Running live detection", "#34D399")
        last_ui_log: Dict[str, float] = {}
        consecutive_failures = 0

        try:
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp_utc", "class_name", "confidence", "x1", "y1", "x2", "y2"])
                f.flush()
                last_flush = time.monotonic()

                while not self._stop_event.is_set():
                    ok, frame = grabber.read()
                    if not ok or frame is None:
                        consecutive_failures += 1
                        if consecutive_failures > 60:
                            self._push_status("Status: Stream interrupted", "#F87171")
                            break
                        time.sleep(0.02)
                        continue
                    consecutive_failures = 0

                    results = model.predict(
                        source=frame,
                        classes=class_ids,
                        conf=conf_thresh,
                        verbose=False,
                    )
                    res = results[0]
                    annotated = res.plot()
                    now_mono = time.monotonic()
                    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

                    if res.boxes is not None and len(res.boxes) > 0:
                        for box in res.boxes:
                            cls_id = int(box.cls[0].item())
                            conf = float(box.conf[0].item())
                            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                            cls_name = model.names.get(cls_id, str(cls_id))
                            writer.writerow([ts_utc, cls_name, f"{conf:.4f}", x1, y1, x2, y2])

                            if (now_mono - last_ui_log.get(cls_name, 0.0)) >= 1.5:
                                last_ui_log[cls_name] = now_mono
                                self._push_log(f"[{ts_utc}] {cls_name} ({conf:.2f}) [{x1},{y1},{x2},{y2}]")

                    if (now_mono - last_flush) >= 2.0:
                        f.flush()
                        last_flush = now_mono

                    rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                    self._put_latest_frame(Image.fromarray(rgb))
        finally:
            grabber.release()
            self._push_status("Status: Idle", "#9CA3AF")

    # ------------------------------------------------------------------
    # Thread-Safe UI Helpers
    # ------------------------------------------------------------------

    def _push_log(self, msg: str) -> None:
        try:
            self._log_queue.put_nowait(msg)
        except queue.Full:
            pass

    def _push_status(self, text: str, color: str) -> None:
        try:
            self._status_queue.put_nowait((text, color))
        except queue.Full:
            pass

    def _set_status(self, text: str, color: str) -> None:
        self.status_label.configure(text=text, text_color=color)

    def _append_log(self, msg: str) -> None:
        self.log_box.configure(state="normal")
        self.log_box.insert("end", msg + "\n")

        # Keep textbox bounded so long sessions don't slow down the UI.
        line_count = int(self.log_box.index("end-1c").split(".")[0])
        if line_count > self.MAX_LOG_LINES:
            self.log_box.delete("1.0", f"{line_count - self.MAX_LOG_LINES}.0")

        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def _poll_queues(self) -> None:
        # Update status
        while True:
            try:
                text, color = self._status_queue.get_nowait()
            except queue.Empty:
                break
            self._set_status(text, color)
            if text in (
                "Status: Idle",
                "Status: Failed to open camera/RTSP stream",
                "Status: Stream interrupted",
            ):
                self.start_btn.configure(state="normal")
                self.stop_btn.configure(state="disabled")

        # Update detection log
        while True:
            try:
                msg = self._log_queue.get_nowait()
            except queue.Empty:
                break
            self._append_log(msg)

        # Update video frame (keep aspect ratio)
        latest_img: Optional[Image.Image] = None
        while True:
            try:
                latest_img = self._frame_queue.get_nowait()
            except queue.Empty:
                break

        if latest_img is not None:
            w = max(320, self.video_frame.winfo_width() - 16)
            h = max(240, self.video_frame.winfo_height() - 16)
            latest_img.thumbnail((w, h))
            self._current_ctk_image = ctk.CTkImage(
                light_image=latest_img,
                dark_image=latest_img,
                size=latest_img.size,
            )
            self.video_label.configure(image=self._current_ctk_image, text="")

        self.after(30, self._poll_queues)

    def _on_close(self) -> None:
        self._stop_event.set()
        if self._worker and self._worker.is_alive():
            self._worker.join(timeout=1.5)
        self.destroy()


if __name__ == "__main__":
    app = DetectionApp()
    app.mainloop()

"""
Live Product Detector (Gemini Vision)
=====================================
A Tkinter desktop app that:
  1. Loads a product list (name + price) from a CSV-like text file.
  2. Shows a live camera preview.
  3. When you click "Snap & detect", it captures the current frame and sends
     that single image to Google's Gemini vision model, which identifies which
     listed product is in the photo. The match (name + price) is appended to
     the on-screen log.

Detection is gated: you must load a product file before the camera/snap
controls become usable.

Requirements:  pip install -r requirements.txt
API key:       put your key in a .env file next to this script, as:
                   gemini_api_key=YOUR_KEY_HERE
Model:         defaults to gemini-2.5-flash (free tier, fast). Override with the
               GEMINI_MODEL env var.
"""

import os
import sys
import threading
from datetime import datetime
from typing import Optional

import cv2
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk

try:
    from google import genai
    from google.genai import types
    from pydantic import BaseModel
except ImportError:
    genai = None
    types = None
    BaseModel = object  # type: ignore


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
PREVIEW_MAX_WIDTH = 640             # camera preview width on screen
FRAME_SEND_MAX_WIDTH = 1024         # downscale snapped frame before sending
CAMERA_INDEX = 0


# --------------------------------------------------------------------------- #
# Minimal .env loader (avoids a python-dotenv dependency)
# --------------------------------------------------------------------------- #
def load_env(path: str = ".env") -> None:
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def get_api_key() -> Optional[str]:
    return (os.environ.get("gemini_api_key")
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY"))


# --------------------------------------------------------------------------- #
# Product file parsing  (flexible CSV-like:  name<sep>price  per line)
# --------------------------------------------------------------------------- #
def _looks_like_price(token: str) -> Optional[float]:
    cleaned = token.strip().lstrip("$£€").replace(",", "")
    try:
        return float(cleaned)
    except ValueError:
        return None


def load_products(path: str) -> dict[str, str]:
    """Parse a CSV-like file into {product_name: price_string}."""
    products: dict[str, str] = {}
    with open(path, "r", encoding="utf-8-sig") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            for sep in ("\t", ",", ";", "|"):
                if sep in line:
                    parts = [p.strip() for p in line.split(sep)]
                    break
            else:
                parts = [line]

            if len(parts) < 2:
                continue
            price = _looks_like_price(parts[-1])
            if price is None:
                continue  # header row or malformed — skip it
            name = " ".join(p for p in parts[:-1] if p).strip()
            if name:
                products[name] = f"{price:.2f}"
    return products


# --------------------------------------------------------------------------- #
# Vision detection via Gemini
# --------------------------------------------------------------------------- #
class Detection(BaseModel):
    visible: bool          # is any listed product clearly visible?
    product_name: str      # exact name from the list, or "none"
    note: str              # short description of what was seen


SYSTEM_INSTRUCTIONS = (
    "You are a point-of-sale product recognizer. You are shown a single photo "
    "and a list of known products. Identify which ONE known product is being "
    "presented most prominently in the photo (e.g. held up or placed in front "
    "of the camera). Respond with the product's EXACT name as it appears in the "
    "known-products list. If no listed product is clearly visible, set "
    "product_name to 'none' and visible to false. Never invent a product that "
    "is not in the list."
)


class Detector:
    """Wraps the Gemini client and a single-image recognition call."""

    def __init__(self):
        self.client = None
        self.error = None
        if genai is None:
            self.error = "The 'google-genai' / 'pydantic' packages are not installed."
            return
        key = get_api_key()
        if not key:
            self.error = "No Gemini API key found (set gemini_api_key in .env)."
            return
        try:
            self.client = genai.Client(api_key=key)
        except Exception as exc:  # noqa: BLE001
            self.error = f"Could not create Gemini client: {exc}"

    @property
    def ready(self) -> bool:
        return self.client is not None

    @staticmethod
    def _encode_frame(frame) -> bytes:
        """Downscale + JPEG-encode a BGR frame to raw bytes."""
        h, w = frame.shape[:2]
        if w > FRAME_SEND_MAX_WIDTH:
            scale = FRAME_SEND_MAX_WIDTH / w
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise RuntimeError("Failed to JPEG-encode the camera frame.")
        return buf.tobytes()

    def detect(self, frame, product_names: list[str]) -> Detection:
        """Send one snapped image to Gemini and return a parsed Detection."""
        jpeg = self._encode_frame(frame)
        product_block = "Known products:\n" + "\n".join(f"- {n}" for n in product_names)

        response = self.client.models.generate_content(
            model=MODEL,
            contents=[
                types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"),
                f"{product_block}\n\nWhich known product is shown in this photo?",
            ],
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTIONS,
                response_mime_type="application/json",
                response_schema=Detection,
                temperature=0,
            ),
        )
        # google-genai parses response_schema into the pydantic model for us
        parsed = response.parsed
        if parsed is None:
            raise RuntimeError(f"Model returned no parseable result: {response.text!r}")
        return parsed


# --------------------------------------------------------------------------- #
# GUI application
# --------------------------------------------------------------------------- #
class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Live Product Detector — Gemini")
        self.root.geometry("1100x640")
        self.root.minsize(900, 560)

        self.products: dict[str, str] = {}
        self.detector = Detector()

        self.cap: Optional[cv2.VideoCapture] = None
        self.camera_running = False
        self.latest_frame = None
        self._photo = None                  # keep a ref so Tk doesn't GC it
        self.detect_in_flight = False

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        if self.detector.error:
            self.log(f"[setup] {self.detector.error}", tag="error")
            self.log("[setup] Detection is disabled until the issue above is fixed.",
                     tag="error")

    # ---- UI construction ------------------------------------------------- #
    def _build_ui(self):
        toolbar = ttk.Frame(self.root, padding=8)
        toolbar.pack(side=tk.TOP, fill=tk.X)

        self.btn_load = ttk.Button(toolbar, text="📂 Upload product file",
                                   command=self.on_load_file)
        self.btn_load.pack(side=tk.LEFT)

        self.btn_camera = ttk.Button(toolbar, text="▶ Start camera",
                                     command=self.on_toggle_camera, state=tk.DISABLED)
        self.btn_camera.pack(side=tk.LEFT, padx=(8, 0))

        self.btn_snap = ttk.Button(toolbar, text="📸 Snap & detect",
                                   command=self.on_snap, state=tk.DISABLED)
        self.btn_snap.pack(side=tk.LEFT, padx=(8, 0))

        ttk.Label(toolbar, text=f"Model: {MODEL}").pack(side=tk.RIGHT)

        # main split: video left, log right
        body = ttk.Frame(self.root, padding=(8, 0, 8, 8))
        body.pack(fill=tk.BOTH, expand=True)

        left = ttk.LabelFrame(body, text="Camera", padding=6)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.video_label = ttk.Label(
            left, anchor="center", foreground="#666",
            text="\n\nLoad a product file, then start the camera.")
        self.video_label.pack(fill=tk.BOTH, expand=True)

        right = ttk.LabelFrame(body, text="Detection log", padding=6)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(8, 0))
        self.log_text = tk.Text(right, width=44, height=20, state=tk.DISABLED,
                                wrap=tk.WORD, font=("Consolas", 10))
        self.log_text.pack(fill=tk.BOTH, expand=True)
        self.log_text.tag_config("hit", foreground="#0a7d00")
        self.log_text.tag_config("miss", foreground="#999")
        self.log_text.tag_config("error", foreground="#c0392b")
        self.log_text.tag_config("info", foreground="#333")

        self.status = tk.StringVar(value="Ready. Upload a product file to begin.")
        ttk.Label(self.root, textvariable=self.status, relief=tk.SUNKEN,
                  anchor="w", padding=4).pack(side=tk.BOTTOM, fill=tk.X)

    # ---- logging --------------------------------------------------------- #
    def log(self, message: str, tag: str = "info"):
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_text.config(state=tk.NORMAL)
        self.log_text.insert(tk.END, f"[{ts}] {message}\n", tag)
        self.log_text.see(tk.END)
        self.log_text.config(state=tk.DISABLED)

    def set_status(self, text: str):
        self.status.set(text)

    # ---- product file ---------------------------------------------------- #
    def on_load_file(self):
        path = filedialog.askopenfilename(
            title="Select product file",
            filetypes=[("Text/CSV files", "*.csv *.txt"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            products = load_products(path)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Could not read file", str(exc))
            return
        if not products:
            messagebox.showwarning(
                "No products found",
                "Couldn't parse any 'name, price' rows from that file.\n"
                "Each line should look like:  Coca Cola, 2.50")
            return

        self.products = products
        self.log(f"Loaded {len(products)} products from {os.path.basename(path)}.")
        for name, price in products.items():
            self.log(f"   • {name} — ${price}", tag="info")

        self.btn_camera.config(state=tk.NORMAL)
        self.set_status(f"{len(products)} products loaded. Start the camera to detect.")

    # ---- camera ---------------------------------------------------------- #
    def on_toggle_camera(self):
        if self.camera_running:
            self._stop_camera()
        else:
            self._start_camera()

    def _start_camera(self):
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else 0
        self.cap = cv2.VideoCapture(CAMERA_INDEX, backend)
        if not self.cap or not self.cap.isOpened():
            messagebox.showerror("Camera error",
                                 f"Could not open camera index {CAMERA_INDEX}.")
            self.cap = None
            return

        self.camera_running = True
        self.btn_camera.config(text="⏹ Stop camera")
        if self.detector.ready:
            self.btn_snap.config(state=tk.NORMAL)
        self.set_status("Camera running. Aim at a product and click 'Snap & detect'.")
        self._update_frame()

    def _stop_camera(self):
        self.camera_running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.btn_camera.config(text="▶ Start camera")
        self.btn_snap.config(state=tk.DISABLED)
        self.video_label.config(image="", text="\n\nCamera stopped.")
        self._photo = None
        self.set_status("Camera stopped.")

    def _update_frame(self):
        """Runs on the Tk main loop; reads + displays one frame, then reschedules."""
        if not self.camera_running or not self.cap:
            return
        ok, frame = self.cap.read()
        if ok:
            self.latest_frame = frame
            self._show_frame(frame)
        self.root.after(30, self._update_frame)

    def _show_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        if w > PREVIEW_MAX_WIDTH:
            scale = PREVIEW_MAX_WIDTH / w
            rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)))
        image = Image.fromarray(rgb)
        self._photo = ImageTk.PhotoImage(image)
        self.video_label.config(image=self._photo, text="")

    # ---- snap & detect --------------------------------------------------- #
    def on_snap(self):
        if self.latest_frame is None:
            self.log("No camera frame available yet.", tag="error")
            return
        if not self.detector.ready or self.detect_in_flight:
            return
        self.detect_in_flight = True
        self.btn_snap.config(state=tk.DISABLED)
        self.set_status("📸 Snapped — analyzing photo…")
        self.log("📸 Snapped a photo, sending to Gemini…", tag="info")
        # copy the frame so the camera loop can keep mutating its buffer
        frame_copy = self.latest_frame.copy()
        names = list(self.products.keys())
        threading.Thread(
            target=self._detection_worker, args=(frame_copy, names), daemon=True
        ).start()

    def _detection_worker(self, frame, names: list[str]):
        """Runs off the main thread; posts results back via root.after."""
        try:
            result = self.detector.detect(frame, names)
        except Exception as exc:  # noqa: BLE001
            self.root.after(0, self._detection_done, None, str(exc))
            return
        self.root.after(0, self._detection_done, result, None)

    def _detection_done(self, result: Optional[Detection], error: Optional[str]):
        self.detect_in_flight = False
        if self.camera_running and self.detector.ready:
            self.btn_snap.config(state=tk.NORMAL)
        self.set_status("Camera running. Aim at a product and click 'Snap & detect'.")

        if error:
            self.log(f"Detection failed: {error}", tag="error")
            return

        name = (result.product_name or "").strip()
        if result.visible and name and name.lower() != "none":
            price = self.products.get(name)
            if price is None:  # case-insensitive fallback
                for n, p in self.products.items():
                    if n.lower() == name.lower():
                        price, name = p, n
                        break
            if price is not None:
                self.log(f"✓ {name}  —  ${price}", tag="hit")
            else:
                self.log(f"? Saw '{name}' but it's not in the price list.", tag="miss")
        else:
            note = (result.note or "").strip() or "no listed product detected"
            self.log(f"— No product detected ({note})", tag="miss")

    # ---- shutdown -------------------------------------------------------- #
    def _on_close(self):
        self.camera_running = False
        if self.cap:
            self.cap.release()
        self.root.destroy()


def main():
    load_env()  # pull gemini_api_key from .env before building the Detector
    root = tk.Tk()
    try:
        ttk.Style().theme_use("vista" if sys.platform == "win32" else "clam")
    except tk.TclError:
        pass
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()

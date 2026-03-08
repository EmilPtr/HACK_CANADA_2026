"""
FastAPI server – YOLO phone detection on drone RTMP stream.
Inference runs in a separate thread so streaming never blocks.

Usage:  python server.py
Open:   http://localhost:8000
"""

import asyncio
import json
import threading
import time
import os
from contextlib import asynccontextmanager
from dotenv import load_dotenv

load_dotenv()

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO
from twilio.rest import Client as TwilioClient

# ── Config ──────────────────────────────────────────────────────────
RTMP_URL = os.getenv("RTMP_URL", "rtmp://localhost:1935/drone")
INFERENCE_SIZE = 640
JPEG_QUALITY = 70
YOLO_CONF = 0.15
ALERT_CONF = 0.20

# ── Twilio config ───────────────────────────────────────────────────
TWILIO_SID = os.getenv("TWILIO_SID")
TWILIO_TOKEN = os.getenv("TWILIO_TOKEN")
TWILIO_FROM = os.getenv("TWILIO_FROM")  # Your Twilio phone number
ALERT_TO = os.getenv("ALERT_TO")        # Recipient phone number

twilio_client = None
if TWILIO_SID and TWILIO_TOKEN:
    twilio_client = TwilioClient(TWILIO_SID, TWILIO_TOKEN)
    print(f"Twilio ready: {TWILIO_FROM} -> {ALERT_TO}", flush=True)
else:
    print("WARNING: Twilio credentials not set. SMS disabled.", flush=True)

# ── Shared state ────────────────────────────────────────────────────
latest_frame: bytes | None = None
latest_alerts: list = []
# Latest detections from YOLO (drawn on every frame until updated)
latest_boxes: list = []  # [(x1,y1,x2,y2, label, conf), ...]

# ── Model ───────────────────────────────────────────────────────────
model = YOLO("best.pt")
model.fuse()


@asynccontextmanager
async def lifespan(app):
    yield

app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def index():
    with open("static/index.html") as f:
        return HTMLResponse(f.read())


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            frame = latest_frame
            alerts = latest_alerts
            if frame:
                await ws.send_bytes(frame)
            for alert in alerts:
                await ws.send_text(json.dumps(alert))
            await asyncio.sleep(0.033)  # 30 fps cap
    except WebSocketDisconnect:
        pass


@app.post("/api/sms")
async def send_sms(request: Request):
    data = await request.json()
    message = data.get("message", "")
    if not twilio_client or not TWILIO_FROM or not ALERT_TO:
        return JSONResponse({"status": "error", "detail": "Twilio not configured"}, status_code=500)
    try:
        twilio_client.messages.create(
            body=message,
            from_=TWILIO_FROM,
            to=ALERT_TO
        )
        print(f"SMS sent: {message}", flush=True)
        return JSONResponse({"status": "sent"})
    except Exception as e:
        print(f"SMS error: {e}", flush=True)
        return JSONResponse({"status": "error", "detail": str(e)}, status_code=500)


# ── Capture thread: always grabs latest frame ──────────────────────
class FrameGrabber(threading.Thread):
    def __init__(self, url: str):
        super().__init__(daemon=True)
        self.url = url
        self.frame: np.ndarray | None = None
        self._running = True

    def run(self):
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        while self._running:
            ret, frame = cap.read()
            if not ret:
                cap.release()
                time.sleep(0.5)
                cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                continue
            self.frame = frame  # Atomic under GIL
        cap.release()

    def grab(self) -> np.ndarray | None:
        return self.frame


# ── Inference thread: runs YOLO as fast as it can ──────────────────
class InferenceWorker(threading.Thread):
    def __init__(self, grabber: FrameGrabber):
        super().__init__(daemon=True)
        self.grabber = grabber
        self._running = True

    def run(self):
        global latest_boxes, latest_alerts
        while self._running:
            frame = self.grabber.grab()
            if frame is None:
                time.sleep(0.01)
                continue

            results = model(frame, imgsz=INFERENCE_SIZE, conf=YOLO_CONF, verbose=False)

            boxes = []
            alerts = []
            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                label = results[0].names[cls_id]
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                boxes.append((int(x1), int(y1), int(x2), int(y2), label, conf))

                if label.lower() == "phone" and conf > ALERT_CONF:
                    alerts.append({
                        "type": "alert",
                        "message": f"Phone detected! ({conf:.0%} confidence)",
                        "confidence": round(conf, 3),
                    })

            latest_boxes = boxes   # Atomic under GIL
            latest_alerts = alerts


def draw_boxes(frame: np.ndarray, boxes: list) -> np.ndarray:
    """Draw cached bounding boxes onto frame. Very fast."""
    for (x1, y1, x2, y2, label, conf) in boxes:
        color = (0, 255, 0) if label.lower() == "phone" else (255, 128, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return frame


def start_server():
    import uvicorn
    try:
        os.system("fuser -k 8000/tcp 2>/dev/null")
    except Exception:
        pass
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")


def main():
    global latest_frame

    # Web server in background
    threading.Thread(target=start_server, daemon=True).start()

    # Start frame grabber
    print(f"Connecting to RTMP: {RTMP_URL}", flush=True)
    grabber = FrameGrabber(RTMP_URL)
    grabber.start()

    # Wait for first frame
    while grabber.grab() is None:
        time.sleep(0.1)
    print("RTMP stream connected.", flush=True)

    # Start inference worker (runs YOLO in background)
    worker = InferenceWorker(grabber)
    worker.start()
    print("Inference worker started.", flush=True)

    encode_params = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]

    # Main loop: grab frame → overlay boxes → encode → broadcast
    # This loop is NOT blocked by YOLO — it runs at capture speed
    while True:
        frame = grabber.grab()
        if frame is None:
            time.sleep(0.01)
            continue

        # Overlay latest detections (from background YOLO thread)
        annotated = draw_boxes(frame, latest_boxes)

        # Encode and publish
        _, buf = cv2.imencode(".jpg", annotated, encode_params)
        latest_frame = buf.tobytes()


if __name__ == "__main__":
    main()

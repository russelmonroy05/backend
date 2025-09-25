from fastapi import FastAPI, File, UploadFile, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from ultralytics import YOLO
from typing import List
import io
from PIL import Image

app = FastAPI()

# Allow requests from any origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load YOLO model
model = YOLO("yolov8n.pt")  # replace with your trained model if you have one

# Store connected websocket clients
connected_clients: List[WebSocket] = []

# --- Camera detection endpoint ---
@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        results = model.predict(image)

        detections = []
        for r in results:
            for box in r.boxes.xyxy.tolist():
                detections.append({
                    "class": r.names[int(box[5])] if hasattr(r, "names") else "object",
                    "confidence": float(box[4])
                })
        return JSONResponse({"detections": detections})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

# --- WebSocket endpoint for ESP32 / App communication ---
@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    connected_clients.append(ws)
    try:
        while True:
            data = await ws.receive_text()
            # Broadcast data to all connected clients
            for client in connected_clients:
                if client != ws:
                    await client.send_text(data)
    except:
        connected_clients.remove(ws)

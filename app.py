from flask import Flask, render_template, Response
import cv2
import torch
import threading
import queue
from ultralytics import YOLO


app = Flask(__name__)

# Load the YOLOv8 model
model = YOLO('models/best.pt')

# Queue for frames
frame_queue = queue.Queue(maxsize=1)

def capture_frames():
    cap = cv2.VideoCapture(0)  # Capture video from the webcam
    
    while True:
        success, frame = cap.read()
        if not success:
            break
        
        if frame_queue.empty():
            frame_queue.put(frame)

    cap.release()

def process_frames():
    while True:
        if not frame_queue.empty():
            frame = frame_queue.get()

            # Resize frame for faster processing
            small_frame = cv2.resize(frame, (320, 240))  # Adjust resolution
            
            # Run YOLO model for detection
            results = model(small_frame)
            
            # Draw bounding boxes on the frame
            processed_frame = cv2.resize(results[0].plot(), (frame.shape[1], frame.shape[0]))

            # Encode the frame as JPEG
            ret, buffer = cv2.imencode('.jpg', processed_frame)
            frame = buffer.tobytes()

            # Yield the frame in byte format
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/prediction')
def prediction():
    return render_template('prediction.html')

@app.route('/video_feed')
def video_feed():
    return Response(process_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    # Start frame capture on a separate thread
    thread = threading.Thread(target=capture_frames)
    thread.start()

    app.run(debug=True)

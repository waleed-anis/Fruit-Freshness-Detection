import cv2
from ultralytics import YOLO

# Load the YOLO model
model = YOLO('models/best.pt')

# Start the webcam feed
cap = cv2.VideoCapture(3)  # 0 is the default camera

while True:
    # Capture frame-by-frame
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    # Perform inference on the frame
    results = model(frame)

    # Process the results and annotate the frame
    annotated_frame = results[0].plot()

    # Display the frame with annotations
    cv2.imshow('YOLOv8 - Object Detection', annotated_frame)

    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# When everything is done, release the capture
cap.release()
cv2.destroyAllWindows()

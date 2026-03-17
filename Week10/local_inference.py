
import cv2
from ultralytics import YOLO
import numpy as np

# Path to the exported ONNX model
model_path = r"/Users/niracha/Library/CloudStorage/OneDrive-bu.ac.th/68_2_CS483/Week10/best.onnx"

# List of class names used during training
class_names = ['1 bahts', '10 bahts', '2 bahts', '5 bahts']

# Load the YOLO ONNX model
model = YOLO(model_path)

# Initialize the webcam
cap = cv2.VideoCapture(0)  # 0 for default webcam

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Webcam opened successfully. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to grab frame.")
        break

    # Perform object detection
    results = model.predict(source=frame, save=False, imgsz=640, conf=0.85) # conf is confidence threshold

    # Annotate the frame with bounding boxes, confidence scores, and class labels
    annotated_frame = frame.copy()
    for r in results:
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = round(float(box.conf[0]), 2)
            cls = int(box.cls[0])
            label = class_names[cls]

            # Draw bounding box
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Prepare label text
            text = f'{label} {conf}'

            # Put label on top of box
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.7
            font_thickness = 2
            text_size = cv2.getTextSize(text, font, font_scale, font_thickness)[0]
            cv2.rectangle(annotated_frame, (x1, y1 - text_size[1] - 10), (x1 + text_size[0], y1), (0, 255, 0), -1)
            cv2.putText(annotated_frame, text, (x1, y1 - 5), font, font_scale, (0, 0, 0), font_thickness, cv2.LINE_AA)

    # Display the annotated frame
    cv2.imshow('YOLOv8 Local Inference', annotated_frame)

    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam and destroy all OpenCV windows
cap.release()
cv2.destroyAllWindows()
print("Webcam released and windows closed.")

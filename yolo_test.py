import cv2
from ultralytics import YOLO
import math
import random

# --- Configuration ---
MODEL_PATH = r"/home/mitsdu/atm_experiment/best1.pt"
VIDEO_PATH = r"/home/mitsdu/atm_experiment/videos/31.mp4"
CONFIDENCE_THRESHOLD = 0.4
# ---------------------

def run_video_detection():
    print(f"Loading model from: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    class_names = model.names
    print(f"Model classes: {class_names}")

    # --- NEW: Create a list of random colors for each class ---
    colors = [(random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)) for _ in range(len(class_names))]

    print(f"Opening video file: {VIDEO_PATH}")
    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print(f"Error: Could not open video file at {VIDEO_PATH}")
        return

    print("Processing video... Press 'q' to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, stream=True, verbose=False)

        for result in results:
            for box in result.boxes:
                if box.conf[0] > CONFIDENCE_THRESHOLD:
                    class_id = int(box.cls[0])
                    class_name = class_names[class_id]
                    
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    confidence = math.ceil(box.conf[0] * 100) / 100
                    
                    # --- NEW: Get the color for the specific class ---
                    color = colors[class_id]
                    
                    # Draw bounding box and label with the class-specific color
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    label = f"{class_name}: {confidence}"
                    cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.imshow("YOLOv8 Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Video processing finished.")

if __name__ == '__main__':
    run_video_detection()

from ultralytics import YOLO
import cv2
import time

model_path = r"C:\Users\Ojas\Desktop\challenging task 1\runs\detect\yolo_build_run\finetuned_model\weights\best.pt"
model = YOLO(model_path)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    raise SystemExit

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps_out = 20.0

out = cv2.VideoWriter(
    "webcam_output.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps_out,
    (frame_width, frame_height)
)

prev_time = 0
print("Webcam started successfully.")
print("Press Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame.")
        break

    results = model(frame, conf=0.25)
    annotated_frame = results[0].plot()

    current_time = time.time()
    fps = 1 / (current_time - prev_time) if prev_time else 0
    prev_time = current_time

    cv2.putText(
        annotated_frame,
        f"FPS: {int(fps)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    out.write(annotated_frame)
    cv2.imshow("YOLO Webcam Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

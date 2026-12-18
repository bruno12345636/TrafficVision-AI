from ultralytics import YOLO
import cv2

model = YOLO("yolo26n.pt")
cap = cv2.VideoCapture("data/traffic.mp4")

if not cap.isOpened():
    raise RuntimeError("No se ha podido abrir el vídeo")

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    results = model.predict(
        frame,
        classes=[0, 1, 2, 3, 5, 7],
        conf=0.4,
        verbose=False
    )

    annotated_frame = results[0].plot()

    cv2.imshow("TrafficVision AI", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
import cv2, os, time
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(0)
out = os.path.join(os.path.expanduser("~"), "Downloads", "shots")
os.makedirs(out, exist_ok=True)

last = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    r = model(frame, verbose=False, classes=[0])[0]
    n = len(r.boxes)
    for b in r.boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(frame, "persons: " + str(n), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    if n > 0 and time.time() - last > 5:
        last = time.time()
        cv2.imwrite(os.path.join(out, time.strftime("shot_%H%M%S.jpg")), frame)
    cv2.imshow("detect", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

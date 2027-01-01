import cv2, os, time
import requests
from ultralytics import YOLO

# التوكن بيتقرا من ملف بره الكود
token_path = os.path.join(os.path.expanduser("~"), "Downloads", "token.txt")
with open(token_path, "r", encoding="utf-8") as f:
    TOKEN = f.read().strip()

API = "https://api.telegram.org/bot" + TOKEN


def get_chat_id():
    # بنجيب الـ chat_id من آخر رسالة وصلت للبوت
    r = requests.get(API + "/getUpdates", timeout=30)
    data = r.json()
    for upd in data.get("result", []):
        msg = upd.get("message") or upd.get("channel_post")
        if msg and "chat" in msg:
            return msg["chat"]["id"]
    return None


def send_photo(path):
    with open(path, "rb") as f:
        r = requests.post(
            API + "/sendPhoto",
            data={"chat_id": CHAT_ID},
            files={"photo": f},
            timeout=60,
        )
    print("telegram:", r.status_code)


CHAT_ID = get_chat_id()
if CHAT_ID is None:
    print("No chat id. Send any message to the bot first, then run again.")
    raise SystemExit(1)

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
        path = os.path.join(out, time.strftime("shot_%H%M%S.jpg"))
        cv2.imwrite(path, frame)
        send_photo(path)
    cv2.imshow("detect_tg", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

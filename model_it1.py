import cv2
from deepface import DeepFace

# Load OpenCV face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

FRAME_SKIP = 5
frame_count = 0
last_emotion = "Detecting..."

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 🔹 Detect faces (FAST + RELIABLE)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(60, 60)
    )

    for (x, y, w, h) in faces:
        # 🔹 Draw square box
        size = max(w, h)
        cx, cy = x + w // 2, y + h // 2
        x1 = max(cx - size // 2, 0)
        y1 = max(cy - size // 2, 0)

        face_img = frame[y1:y1 + size, x1:x1 + size]

        # 🔹 Analyze emotion every N frames
        if frame_count % FRAME_SKIP == 0:
            try:
                analysis = DeepFace.analyze(
                    face_img,
                    actions=["emotion"],
                    enforce_detection=False
                )
                last_emotion = analysis[0]["dominant_emotion"] \
                    if isinstance(analysis, list) else analysis["dominant_emotion"]
            except:
                last_emotion = "Unknown"

        # 🔹 Draw box + label (EVERY FRAME)
        cv2.rectangle(frame, (x1, y1), (x1 + size, y1 + size), (0, 255, 0), 2)
        cv2.putText(
            frame,
            last_emotion,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

    cv2.imshow("Facial Expression Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

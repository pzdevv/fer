import cv2
from deepface import DeepFace

# 1️⃣ Open webcam
cap = cv2.VideoCapture(1)  # 0 = default webcam

# Optional: set resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 780)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 660)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    try:
        # 2️⃣ Analyze the frame for emotion and detection
        result = DeepFace.analyze(frame, actions=["emotion"], enforce_detection=False, detector_backend='retinaface')

        # DeepFace returns a list of dictionaries if multiple faces
        faces = result if isinstance(result, list) else [result]

        for face in faces:
            # Get face bounding box
            x, y, w, h = face["region"]["x"], face["region"]["y"], face["region"]["w"], face["region"]["h"]
            emotion = face["dominant_emotion"]

            # Draw rectangle around face
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Put emotion text above rectangle
            cv2.putText(frame, emotion, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)

    except Exception as e:
        cv2.putText(frame, "No face detected", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)

    # 3️⃣ Display the video
    cv2.imshow("Facial Expression Recognition", frame)

    # 4️⃣ Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 5️⃣ Release resources
cap.release()
cv2.destroyAllWindows()

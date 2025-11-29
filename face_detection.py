import cv2
import mediapipe as mp

# Initializing mediapipe face detection tools
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils

# Setup face detection
face_detection = mp_face_detection.FaceDetection(min_detection_confidence=0.2)

camera = cv2.VideoCapture(0)
running = True

while running:
    status, frame = camera.read()
    if not status:
        running = False

    # Converting from OpenCv bgr to mediapipe rgb
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Processing and detecting faces
    faces = face_detection.process(rgb_frame)

    if faces.detections:
        for face in faces.detections:
            mp_drawing.draw_detection(frame, face)


    cv2.imshow("Camera", frame)

    key = cv2.waitKey(10)
    if key == 32: # 32 is the number code for space bar, 65 is for 1 and 27 is escape
        break

cv2.waitKey(0)
cv2.destroyAllWindows()
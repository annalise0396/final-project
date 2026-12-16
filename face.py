import time
import cv2
from picamera2 import Picamera2

cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)

cam = Picamera2()
config =
cam.create_still_configuration(
    main={"format": "RGB888", "size":
(1280, 720)}
)
cam.configure(config)
cam.start()
time.sleep(2)

frame = cam.capture_array()
cam.stop()

gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(30, 30)
)

print(f"Found {len(face)} face(s)")

for (x, y, w, h) in faces:
    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

cv2.imwrite("detected_faces.jpg", frame)





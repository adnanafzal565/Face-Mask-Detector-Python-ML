import cv2
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

model = load_model("face_mask_model.h5")

face_detector = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

camera = cv2.VideoCapture(0)

while True:

	success, frame = camera.read()

	if not success:
		break

	gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

	faces = face_detector.detectMultiScale(
		gray,
		scaleFactor=1.1,
		minNeighbors=5,
		minSize=(60, 60)
	)

	for (x, y, w, h) in faces:

		face = frame[y:y+h, x:x+w]

		face_rgb = cv2.cvtColor(
			face,
			cv2.COLOR_BGR2RGB
		)

		face_rgb = cv2.resize(
			face_rgb,
			(224, 224)
		)

		face_rgb = np.array(face_rgb)
		face_rgb = preprocess_input(face_rgb)

		face_rgb = np.expand_dims(
			face_rgb,
			axis=0
		)

		prediction = model.predict(
		    face_rgb,
		    verbose=0
		)[0]

		mask_prob = prediction[0]
		no_mask_prob = prediction[1]

		if mask_prob > no_mask_prob:

		    label = f"MASK {mask_prob:.2f}"

		    color = (0, 255, 0)

		else:

		    label = f"NO MASK {no_mask_prob:.2f}"

		    color = (0, 0, 255)

		cv2.rectangle(
		    frame,
		    (x, y),
		    (x + w, y + h),
		    color,
		    2
		)

		cv2.putText(
		    frame,
		    label,
		    (x, y - 10),
		    cv2.FONT_HERSHEY_SIMPLEX,
		    0.7,
		    color,
		    2
		)

	cv2.imshow(
		"Face Mask Detector",
		frame
	)

	key = cv2.waitKey(1)

	if key == ord("q"):
		break

camera.release()
cv2.destroyAllWindows()


import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("emotion_detection.h5",compile=False)

emotions = ['angry','disgust','fear','happy','neutral','sad','surprise']

print("Model Loaded Successfully")

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

cap = cv2.VideoCapture(0)


def detect_emotion():

    ret, frame = cap.read()

    if not ret:
        return "neutral"

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray,1.3,5)

    detected_emotion = "neutral"

    for (x,y,w,h) in faces:

        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)

    
        face = gray[y:y+h, x:x+w]

        
        face = cv2.resize(face,(48,48))

        
        face = face / 255.0

        
        face = np.reshape(face,(1,48,48,1))

        
        prediction = model.predict(face)

        emotion_index = np.argmax(prediction)

        detected_emotion = emotions[emotion_index]

       
        cv2.putText(frame, detected_emotion,(x,y-10),
        cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,255,0),2)

    cv2.imshow("Emotion Detection", frame)

    return detected_emotion


while True:

    emotion = detect_emotion()

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
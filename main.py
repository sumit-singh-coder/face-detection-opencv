import cv2

video_cap = cv2.VideoCapture(1)
face_cap = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


while True:
    ret , frame = video_cap.read()
    col = cv2.cvtColor(frame ,cv2.COLOR_BGR2GRAY)
    faces = face_cap.detectMultiScale(
        col,
        flags = cv2.CASCADE_SCALE_IMAGE,
        scaleFactor=1.1,
        minNeighbors=10,
        minSize=(30,30),
    )

    #for rectangle
    for (x,y,w,h) in faces:
        cv2.rectangle(frame , (x,y) , (x+w,y+h) , (0,255,0) , 2)
    cv2.imshow("video" ,frame)

    if cv2.waitKey(1) == ord("s"):
        break
video_cap.release()    
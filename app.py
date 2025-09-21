from flask import Flask, render_template, Response
import cv2
import face_recognition
import numpy as np
import os
import csv
from datetime import datetime
import pandas as pd

app = Flask(__name__)

# ----------------- Load Student Images -----------------
path = 'dataset'
images = []
studentNames = []
myList = os.listdir(path)

for file in myList:
    img = cv2.imread(f'{path}/{file}')
    images.append(img)
    studentNames.append(os.path.splitext(file)[0])

def findEncodings(images):
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encode = face_recognition.face_encodings(img)[0]
        encodeList.append(encode)
    return encodeList

encodeListKnown = findEncodings(images)

# ----------------- Attendance Function -----------------
def markAttendance(name):
    file_exists = os.path.isfile('attendance.csv')
    with open('attendance.csv', 'a+', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Name", "Time"])
        df = pd.read_csv("attendance.csv")
        if name not in df['Name'].values:
            now = datetime.now()
            dtString = now.strftime('%H:%M:%S')
            writer.writerow([name, dtString])

# ----------------- Camera Setup -----------------
camera = cv2.VideoCapture(0)

def gen_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            small_frame = cv2.resize(frame, (0, 0), None, 0.25, 0.25)
            rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

            facesCurFrame = face_recognition.face_locations(rgb_small_frame)
            encodesCurFrame = face_recognition.face_encodings(rgb_small_frame, facesCurFrame)

            for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):
                matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
                faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)
                matchIndex = np.argmin(faceDis)

                if matches[matchIndex]:
                    name = studentNames[matchIndex].upper()
                    y1, x2, y2, x1 = faceLoc
                    y1, x2, y2, x1 = y1*4, x2*4, y2*4, x1*4
                    cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
                    cv2.putText(frame, name, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)
                    markAttendance(name)

            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

# ----------------- Routes -----------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/report')
def report():
    if not os.path.exists("attendance.csv"):
        return "No attendance data yet."
    df = pd.read_csv("attendance.csv")
    total_students = len(studentNames)
    present = df['Name'].nunique()
    absent = total_students - present
    return render_template("attendance.html", present=present, absent=absent)

if __name__ == "__main__":
    app.run(debug=True)

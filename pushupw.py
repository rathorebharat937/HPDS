import cv2
import numpy as np
import cvzone
from cvzone.PoseModule import PoseDetector
import math

cap = cv2.VideoCapture(0)
detector = PoseDetector(trackCon=0.7, detectionCon=0.7)

counter = 0
direction = 0  # 0 = down, 1 = up

def find_angle(p1, p2, p3):  # Returns the angle between the two vectors formed by these points
    x1, y1 = p1[1:3]
    x2, y2 = p2[1:3]
    x3, y3 = p3[1:3]
    angle = math.degrees(math.atan2(y3 - y2, x3 - x2) - math.atan2(y1 - y2, x1 - x2))
    if angle < 0:
        angle += 360
    return angle

while True:
    success, img = cap.read()
    img = cv2.resize(img, (1000, 600))
    img = detector.findPose(img, draw=True)   # The updated image with the drawn pose is returned and stored back in img
    lmList, _ = detector.findPosition(img, draw=False)  # lmList will contain the positions (x, y) of the detected landmarks

    if lmList:
        # Left Arm
        left_angle = find_angle(lmList[11], lmList[13], lmList[15])  # Calculates the angle b/w shoulder, elbow and wrist. Used to determine how bent the arm is
        left_percent = np.interp(left_angle, [90, 160], [100, 0])

        # Right Arm
        right_angle = find_angle(lmList[12], lmList[14], lmList[16])
        right_percent = np.interp(right_angle, [90, 160], [100, 0])

        avg = (left_percent + right_percent) / 2

        # Push-up counter logic
        if avg > 90:
            if direction == 0:
                counter += 0.5
                direction = 1
        if avg < 10:
            if direction == 1:
                counter += 0.5
                direction = 0

        # Display counter
        cv2.rectangle(img, (650, 50), (800, 130), (255, 255, 255), -1)
        cv2.putText(img, f'Count: {int(counter)}', (660, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

        # Debugging angles
        cv2.putText(img, f'L:{int(left_angle)} R:{int(right_angle)}', (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)

    cv2.imshow("HPEDS Push-Up Counter", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

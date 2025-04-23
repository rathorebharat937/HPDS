import cv2
from cvzone.PoseModule import PoseDetector
import math

cap = cv2.VideoCapture(0)  # Use 0 for default camera
detector = PoseDetector(detectionCon=0.7, trackCon=0.7)

def calculate_angle(x1, y1, x2, y2, x3, y3):
    angle = math.degrees(math.atan2(y3 - y2, x3 - x2) - math.atan2(y1 - y2, x1 - x2))
    angle = abs(angle)
    if angle > 180:
        angle = 360 - angle
    return angle

counter = 0
direction = 0  # 0 = going down, 1 = going up

while True:
    success, img = cap.read()
    img = cv2.resize(img, (640, 480))

    detector.findPose(img, draw=False)
    lmList, _ = detector.findPosition(img, draw=False)

    if lmList:
        # Left leg
        x1, y1 = lmList[23][0:2]  # hip
        x2, y2 = lmList[25][0:2]  # knee
        x3, y3 = lmList[27][0:2]  # ankle

        leftAngle = calculate_angle(x1, y1, x2, y2, x3, y3)

        # Draw left leg points & lines
        cv2.circle(img, (x1, y1), 10, (0, 255, 255), cv2.FILLED)
        cv2.circle(img, (x2, y2), 10, (0, 255, 255), cv2.FILLED)
        cv2.circle(img, (x3, y3), 10, (0, 255, 255), cv2.FILLED)
        cv2.line(img, (x1, y1), (x2, y2), (255, 0, 0), 3)
        cv2.line(img, (x2, y2), (x3, y3), (255, 0, 0), 3)
        cv2.putText(img, f"{int(leftAngle)}", (x2 - 30, y2 - 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

        # Right leg
        x4, y4 = lmList[24][0:2]  # hip
        x5, y5 = lmList[26][0:2]  # knee
        x6, y6 = lmList[28][0:2]  # ankle

        rightAngle = calculate_angle(x4, y4, x5, y5, x6, y6)

        # Draw right leg points & lines
        cv2.circle(img, (x4, y4), 10, (0, 255, 255), cv2.FILLED)
        cv2.circle(img, (x5, y5), 10, (0, 255, 255), cv2.FILLED)
        cv2.circle(img, (x6, y6), 10, (0, 255, 255), cv2.FILLED)
        cv2.line(img, (x4, y4), (x5, y5), (255, 0, 0), 3)
        cv2.line(img, (x5, y5), (x6, y6), (255, 0, 0), 3)
        cv2.putText(img, f"{int(rightAngle)}", (x5 - 30, y5 - 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

        # Average angle
        avgAngle = (leftAngle + rightAngle) / 2

        # Squat counting logic
        if avgAngle < 100:
            if direction == 0:
                counter += 0.5
                direction = 1
        if avgAngle > 160:
            if direction == 1:
                counter += 0.5
                direction = 0

    # Display counter box
    cv2.rectangle(img, (0, 0), (200, 100), (0, 0, 0), -1)
    cv2.putText(img, f"Squats: {int(counter)}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 4)

    cv2.imshow("Squat Counter", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

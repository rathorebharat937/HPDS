import cv2
import time
import math as m
import mediapipe as mp
from plyer import notification

# Track the last notification time
last_notification_time = 0

# Calculate distance bw two points using √ (x2-x1)^2 + (y2-y1)^2
def findDistance(x1, y1, x2, y2):
    dist = m.sqrt((x2-x1) ** 2 + (y2- y1) ** 2)
    return dist


# Calculate angle using dot product
def findAngle(x1, y1, x2, y2):
    theta = m.acos((y2-y1) * (-y1) / (m.sqrt((x2- 1) ** 2 + (y2-y1) ** 2) * y1))  
    degree = int(180 / m.pi) * theta
    return degree


# Function to send alert when bad posture is detected.
def sendWarning():
    global last_notification_time
    current_time = time.time()

    if current_time - last_notification_time >= 3:  # Send notification only if 3 seconds have passed since the last notification
        notification.notify(
            title='Posture Alert',
            message='Warning: Bad posture detected!',
            timeout=10  
        )
        last_notification_time = current_time 
        print("Notification Sent!")
    else:
        print("Skipping notification to prevent spam.")


# Initialize frame counters, set font and colors
good_frames = 0
bad_frames = 0
total_frames = 0
correct_predictions = 0

font = cv2.FONT_HERSHEY_SIMPLEX

colors = {
    'yellow': (0, 255, 255),
    'pink': (255, 0, 255),
    'green': (127, 255, 0),
    'red': (50, 50, 255),
    'blue': (255, 127, 0)
}


# Shortcut to access pose module & loading the pose detection model for use on images or video frames.
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()


if __name__ == "__main__":
    cap = cv2.VideoCapture(0)

    fps = int(cap.get(cv2.CAP_PROP_FPS))  # No of frames
    
    time.sleep(2)

    while cap.isOpened():

        success, image = cap.read()
        if not success:
            print("Null Frames")
            break

        h, w = image.shape[:2]

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convert the BGR image to RGB

        keypoints = pose.process(image)  # Analyzes the image for pose landmarks & store them in keypoints to get info like joint positions

        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)  # Convert the RGB image to BGR

        lm = keypoints.pose_landmarks
        lmPose = mp_pose.PoseLandmark

        if lm:  # Check if landmarks are detected
            # Acquire the landmark coordinates.
            landmarks = {lmPose(i).name: (int(lm.landmark[i].x * w), int(lm.landmark[i].y * h)) for i in range(len(lm.landmark))}

            # Draw landmarks and connect them
            for name, (x, y) in landmarks.items():
                cv2.circle(image, (x, y), 4, colors['yellow'], -1)  # Draw circles for all landmarks

            # Define connections between body points
            connections = [
                (lmPose.LEFT_SHOULDER, lmPose.RIGHT_SHOULDER),
                (lmPose.LEFT_SHOULDER, lmPose.LEFT_ELBOW),
                (lmPose.RIGHT_SHOULDER, lmPose.RIGHT_ELBOW),
                (lmPose.LEFT_ELBOW, lmPose.LEFT_WRIST),
                (lmPose.RIGHT_ELBOW, lmPose.RIGHT_WRIST),
                (lmPose.LEFT_HIP, lmPose.RIGHT_HIP),
                (lmPose.LEFT_HIP, lmPose.LEFT_KNEE),
                (lmPose.RIGHT_HIP, lmPose.RIGHT_KNEE),
                (lmPose.LEFT_KNEE, lmPose.LEFT_ANKLE),
                (lmPose.RIGHT_KNEE, lmPose.RIGHT_ANKLE),
                (lmPose.LEFT_SHOULDER, lmPose.LEFT_HIP),
                (lmPose.RIGHT_SHOULDER, lmPose.RIGHT_HIP),
                (lmPose.LEFT_EAR, lmPose.LEFT_SHOULDER),
                (lmPose.RIGHT_EAR, lmPose.RIGHT_SHOULDER),
            ]

            # Draw lines between connected body parts
            for start, end in connections:
                start_coords = landmarks[start.name]
                end_coords = landmarks[end.name]
                cv2.line(image, start_coords, end_coords, colors['green'], 2)

            # Calculate distance between left shoulder and right shoulder points.
            offset = findDistance(landmarks[lmPose.LEFT_SHOULDER.name][0],
                                  landmarks[lmPose.LEFT_SHOULDER.name][1],
                                  landmarks[lmPose.RIGHT_SHOULDER.name][0],
                                  landmarks[lmPose.RIGHT_SHOULDER.name][1])

            # Assist to align the camera to point at the side view of the person.
            if offset < 100:
                cv2.putText(image, str(int(offset)) + ' Aligned', (w - 150, 30), font, 0.9, colors['green'], 2)
            else:
                cv2.putText(image, str(int(offset)) + ' Not Aligned', (w - 150, 30), font, 0.9, colors['red'], 2)

            # Calculate angles.
            neck_inclination = findAngle(landmarks[lmPose.LEFT_SHOULDER.name][0],
                                          landmarks[lmPose.LEFT_SHOULDER.name][1],
                                          landmarks[lmPose.LEFT_EAR.name][0],
                                          landmarks[lmPose.LEFT_EAR.name][1])
            torso_inclination = findAngle(landmarks[lmPose.LEFT_HIP.name][0],
                                           landmarks[lmPose.LEFT_HIP.name][1],
                                           landmarks[lmPose.LEFT_SHOULDER.name][0],
                                           landmarks[lmPose.LEFT_SHOULDER.name][1])

            # Text for posture and angle inclination
            angle_text_string = f'Neck : {int(neck_inclination)}  Torso : {int(torso_inclination)}'
            cv2.putText(image, angle_text_string, (10, 30), font, 0.9, colors['blue'], 2)

            # Determine whether good posture or bad posture.
            if neck_inclination < 40 and torso_inclination < 10:
                bad_frames = 0
                good_frames += 1
                prediction = 'good'
                cv2.putText(image, "Good Posture", (10, 70), font, 0.9, colors['green'], 2)
            else:
                good_frames = 0
                bad_frames += 1
                prediction = 'bad'
                sendWarning()  # Trigger desktop notification
                cv2.putText(image, "Bad Posture", (10, 70), font, 0.9, colors['red'], 2)

            # Simulating actual label as good for demonstration; replace with actual label in real scenario
            label = 'good'  # Placeholder label for accuracy calculation
            total_frames += 1
            if prediction == label:
                correct_predictions += 1

            # Calculate accuracy
            accuracy = (correct_predictions / total_frames) * 100
            cv2.putText(image, f"Accuracy: {accuracy:.2f}%", (10, h - 40), font, 0.9, colors['blue'], 2)

            # Calculate time in good/bad posture
            good_time = (1 / fps) * good_frames
            bad_time = (1 / fps) * bad_frames

            if good_time > 0:
                cv2.putText(image, f'Good Posture Time: {round(good_time, 1)}s', (10, h - 20), font, 0.9, colors['green'], 2)
            if bad_time > 0:
                cv2.putText(image, f'Bad Posture Time: {round(bad_time, 1)}s', (10, h - 60), font, 0.9, colors['red'], 2)

        # Display the image.
        cv2.imshow('Posture Detection', image)

        # Exit on pressing 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release resources
    cap.release()
    cv2.destroyAllWindows()

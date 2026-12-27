#import pyautogui
from camera import Camera
import cv2
from hand_landmark import HandLandmark
import mediapipe as mp
import time 

def main():
    """
    pyautogui.moveTo(1000, 500, duration=1)
    pyautogui.click()
    pyautogui.write("Hello", interval=0.5)
    """
    hand_landmark_object = HandLandmark()
    camera_object = Camera()
    with hand_landmark_object.HandLandmarker.create_from_options(hand_landmark_object.options) as landmarker:
        while True:
            frame = camera_object.get_frame()
            hand_landmark_object.get_results(landmarker, frame)
            # for the info variables, we have color, thickness and type
            #for the point one we have radius
            lineInfo = (255, 255, 255), 5, 0
            pointInfo = (0, 255, 0), 5, 5, 0
            hand_landmark_object.draw_lines(lineInfo, pointInfo)
            #print(hand_landmark_object.process_results())
            print(hand_landmark_object.create_data("test_0.npy", "test_1.npy"))
            cv2.imshow("Hand Interface", frame)

            if cv2.waitKey(1) == ord('q'):
               break

    camera_object.destroy()


if __name__ == "__main__":
    main()
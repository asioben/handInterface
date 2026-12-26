#import pyautogui
from camera import Camera
import cv2
#from hand_landmark import HandLandmark
import mediapipe as mp
import time 

def main():
    """
    pyautogui.moveTo(1000, 500, duration=1)
    pyautogui.click()
    pyautogui.write("Hello", interval=0.5)
    """
    #hand_landmark_object = HandLandmark()
    camera_object = Camera()
    """with hand_landmark_object.HandLandmarker.create_from_options(hand_landmark_object.options) as landmarker:
        while True:
            rgb = cv2.cvtColor(camera_object.get_frame(), cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = time.monotonic_ns() // 1000000
            landmarker.detect_async(mp_image, timestamp_ms)
            #cv2.imshow("Hand Interface", camera_object.get_frame())

            if cv2.waitKey(1) == ord('q'):
               break

    camera_object.destroy()"""
    while True:
        cv2.imshow("Hand Interface", camera_object.get_frame())
        if cv2.waitKey(1) == ord('q'):
           break
    camera_object.destroy()


if __name__ == "__main__":
    main()
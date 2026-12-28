#import pyautogui
from camera import Camera
import cv2
from hand_landmark import HandLandmark
#import mediapipe as mp
#import time 
from data import Data
import data
import numpy as np

def main():
    
    #pyautogui.moveTo(1000, 500, duration=1)
    #pyautogui.click()
    #pyautogui.dragTo(500, 700, duration=1, button="left")
    #pyautogui.rightClick(x=800, y=500)
    #pyautogui.click(850, 700, duration=5)
    #pyautogui.hotkey("command", "+")
    #pyautogui.hotkey("command", "0")
    #pyautogui.scroll(-1)
    #pyautogui.write("Hello", interval=0.5)
    
    hand_landmark_object = HandLandmark()
    camera_object = Camera()
    data_object = Data()
    with hand_landmark_object.HandLandmarker.create_from_options(hand_landmark_object.options) as landmarker:
        while True:
            frame = camera_object.get_frame()
            hand_landmark_object.get_results(landmarker, frame)
            # for the info variables, we have color, thickness and type
            #for the point one we have radius
            lineInfo = (255, 255, 255), 5, 0
            pointInfo = (0, 255, 0), 5, 5, 0
            hand_landmark_object.draw_lines(lineInfo, pointInfo)
            #result_3D = hand_landmark_object.process_results(0)
            #result_2D = hand_landmark_object.process_results(1)
            """x_0, x_1 = data_object.create_data("train_1_0.npy", "train_1_1.npy", result_3D, result_2D)
            
            
            if cv2.waitKey(1) & 0xFF == ord("e") and data_object.file_empty:
                data_object.first_time = True
                data_object.file_empty = False
                print(data_object.augmentation(15, 0.1, 0.9, 1.1, 0.003))
            
            """
            cv2.imshow("Hand Interface", frame)

            if cv2.waitKey(1) == ord('q'):
               break

    camera_object.destroy()


if __name__ == "__main__":
    main()
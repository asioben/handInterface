import pyautogui
from camera import Camera
import cv2
from hand_landmark import HandLandmark
#import mediapipe as mp
#import time 
#from data import Data
#import data
import numpy as np
from model import Classifier
import mlp
import control
#import math

#constante
DATA_3D = "../data/train_test.npy"
OG_MODEL = "../model/og_3d_model.json"
MODEL_FILE = "../model/3D_model.json"
SCREEN_WIDTH = pyautogui.size().width
SCREEN_HEIGHT = pyautogui.size().height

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
    #data_object = Data()
    classifier_3D = Classifier(True)
    classifier_3D.get_mlp(model=mlp.download_network(MODEL_FILE), name="3D")
    relative_movement = 0
    before_movement = 0
    previous_class = 0
    command = True
    direction = 0
    with hand_landmark_object.HandLandmarker.create_from_options(hand_landmark_object.options) as landmarker:  
        while True:
            frame = camera_object.get_frame()
            #print(int(camera_object.capture.get(cv2.CAP_PROP_FPS)))
            hand_landmark_object.get_results(landmarker, frame)
            # for the info variables, we have color, thickness and type
            #for the point one we have radius
            lineInfo = (255, 255, 255), 5, 0
            pointInfo = (0, 255, 0), 5, 5, 0
            hand_landmark_object.draw_lines(lineInfo, pointInfo)
            result_3D = hand_landmark_object.process_results()

            
            if hand_landmark_object.hand and classifier_3D.trained:
                reference_movement = hand_landmark_object.landmarks[8][0], hand_landmark_object.landmarks[8][1] 
                reference_movement = np.array(reference_movement)
                #print(reference_movement)
                raw_output, prediction = classifier_3D.get_prediction(result_3D.reshape((63, 1)))
                #print(raw_output)
                print(prediction)
                relative_movement = reference_movement - before_movement
                before_movement = reference_movement
                relative_movement[0] *= SCREEN_WIDTH
                relative_movement[1] *= SCREEN_HEIGHT
                print(relative_movement)
                #relative_movement += 1
                command = control.control(prediction, previous_class, np.ceil(relative_movement), direction)
                if prediction == 7:
                    previous_class = previous_class
                elif prediction == 4:
                    if relative_movement[1] < -100 and direction == 0:
                        direction = -1
                    elif relative_movement[1] > 100 and direction == 0:
                        direction = 1
                elif prediction == 6:
                    direction = 0
                else:
                    previous_class = prediction
                #classifier_2D.get_prediction(result_2D.reshape((42, 1)))
                

            cv2.imshow("Hand Interface", frame)
            #pyautogui.write("q")
            if cv2.waitKey(1) == ord('q') or command == False:
               break

    camera_object.destroy()


if __name__ == "__main__":
    main()
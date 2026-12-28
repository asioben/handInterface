import pyautogui
from camera import Camera
import cv2
from hand_landmark import HandLandmark
#import mediapipe as mp
#import time 
from data import Data
import data
import numpy as np
from model import Classifier

#constante
DATA_3D_0 = "train_1_0.npy"
DATA_2D_0 = "train_1_1.npy"
DATA_3D_1 = "train_2_0.npy"
DATA_2D_1 = "train_2_1.npy"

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
    classifier_3D = Classifier(False)
    classifier_2D = Classifier(False)
    y_0 = np.ones((500, ))
    y_1 = np.zeros((500, ))
    y = np.append(y_0, y_1, axis=0)
    print(y.shape)
    first_time = True
    with hand_landmark_object.HandLandmarker.create_from_options(hand_landmark_object.options) as landmarker:
        while True:
            frame = camera_object.get_frame()
            hand_landmark_object.get_results(landmarker, frame)
            # for the info variables, we have color, thickness and type
            #for the point one we have radius
            lineInfo = (255, 255, 255), 5, 0
            pointInfo = (0, 255, 0), 5, 5, 0
            hand_landmark_object.draw_lines(lineInfo, pointInfo)
            result_3D = hand_landmark_object.process_results(0)
            result_2D = hand_landmark_object.process_results(1)
            #print(result_2D, result_3D)
            """x_0, x_1 = data_object.create_data("train_1_0.npy", "train_1_1.npy", result_3D, result_2D)
            
            
            if cv2.waitKey(1) & 0xFF == ord("e") and data_object.file_empty:
                data_object.first_time = True
                data_object.file_empty = False
                print(data_object.augmentation(15, 0.1, 0.9, 1.1, 0.003))
            
            """

            #data_object.create_data(DATA_3D_0, DATA_2D)_0, result_3D, result_2D)
            if cv2.waitKey(1) & 0xFF == ord("w"):
                x_0, x_1 = data_object.load_data(DATA_3D_0, DATA_2D_0)
                x_0_0, x_1_0 = data_object.load_data(DATA_3D_1, DATA_2D_1)
                #x_0 = np.concatenate(x_0_0, axis=0)
                x_0 = np.append(x_0, x_0_0, axis=0)
                x_1 = np.append(x_1, x_1_0, axis=0)
                print(x_0.shape, x_1.shape)

            if data_object.file_modified and cv2.waitKey(1) & 0xFF == ord("e"):
                data_object.augmentation(15, 0.1, 0.9, 1.1, 0.003)
                data_object.file_modified = False
                data_object.first_time = True
            
            if cv2.waitKey(1) & 0xFF == ord("r") and first_time:
                classifier_3D.get_data(x_0, y)
                #classifier_2D.get_data(x_1, y)

                classifier_3D.get_mlp(None, 0.01, 50, 10, (63, 64, 2), "3D")
                #classifier_2D.get_mlp(None, 0.01, 50, 10, (42, 64, 2), "2D")

                classifier_3D.mlp.upload_network("og_3d_model.json")

                first_time = False
  
            if hand_landmark_object.hand and classifier_3D.trained:
                classifier_3D.get_prediction(result_3D.reshape((63, 1)))
                #classifier_2D.get_prediction(result_2D.reshape((42, 1)))
                

            cv2.imshow("Hand Interface", frame)
            #pyautogui.write("q")
            if cv2.waitKey(1) == ord('q'):
               break

    camera_object.destroy()


if __name__ == "__main__":
    main()
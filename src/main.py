#import pyautogui
from camera import Camera
import cv2
from hand_landmark import HandLandmark
#import mediapipe as mp
#import time 
#from data import Data
#import data
#import numpy as np
from model import Classifier
import mlp

#constante
DATA_3D = "../data/train_test.npy"
OG_MODEL = "../model/og_3d_model.json"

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
    classifier_3D.get_mlp(model=mlp.download_network(OG_MODEL), name="3D")
    """
    y_0 = np.ones((500, ))
    y_1 = np.zeros((500, ))
    y = np.append(y_0, y_1, axis=0)
    print(y.shape)
    """
    Y = []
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
          
            """
            if cv2.waitKey(1) & 0xFF == ord("w"):
                X = data_object.load_data(DATA_3D)
                print(X)
            

            if data_object.file_modified and cv2.waitKey(1) & 0xFF == ord("e"):
                data_object.augmentation(15, 0.1, 0.9, 1.1, 0.003)
                data_object.file_modified = False
                data_object.first_time = True
            
            if cv2.waitKey(1) & 0xFF == ord("r") and first_time:
                classifier_3D.get_data(X, Y)
                #classifier_2D.get_data(x_1, y)

                classifier_3D.get_mlp(None, 0.01, 50, 10, (63, 64, 2), "3D")
                #classifier_2D.get_mlp(None, 0.01, 50, 10, (42, 64, 2), "2D")

                classifier_3D.mlp.upload_network(OG_MODEL)

                first_time = False

            """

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
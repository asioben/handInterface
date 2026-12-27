import mediapipe as mp
import cv2
import time
import numpy as np

##CONSTANTE
SCREEN_WIDTH = 1920
SCREEN_HEIGHT = 1080
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),       # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),       # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (0, 17)
]

class HandLandmark():
    def __init__(self):
        self.BaseOptions = mp.tasks.BaseOptions
        self.HandLandmarker = mp.tasks.vision.HandLandmarker
        self.HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        self.VisionRunningMode = mp.tasks.vision.RunningMode

        self.options = self.HandLandmarkerOptions(
            base_options=self.BaseOptions(model_asset_path="../model/hand_landmarker.task"),
            running_mode=self.VisionRunningMode.VIDEO,
            num_hands=1,
        )

        self.X_0 = []
        self.X_1 = []
        self.Y = []

    #prepare the frame for the hand landmark model
    def get_results(self, landmarker, frame):
          self.frame = frame
          rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
          mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
          timestamp_ms = time.monotonic_ns() // 1000000
          self.result = landmarker.detect_for_video(mp_image, timestamp_ms)
          self.landmarks = []
          if self.result.hand_landmarks:
                  for hand in self.result.hand_landmarks:
                        for i in range(len(hand)):
                              self.landmarks.append((hand[i].x, hand[i].y, hand[i].z))

    #draw lines 
    def draw_lines(self, lineInfo, pointInfo):
            if len(self.landmarks) == 0:
                  return None
            
            landmarks = []
            for landmark in self.landmarks:
                  x = int(landmark[0] * SCREEN_WIDTH)
                  y = int(landmark[1] * SCREEN_HEIGHT)
                  landmarks.append((x, y))

            for i, connection in enumerate(CONNECTIONS):
                pos1, pos2 = connection
                color_line, thickness_line, lineType = lineInfo
                color_point, radius ,thickness_point, pointType = pointInfo
                self.frame = cv2.line(self.frame, landmarks[pos1], landmarks[pos2], color=color_line, thickness=thickness_line, lineType=lineType)
                self.frame = cv2.circle(self.frame, landmarks[i], radius, color=color_point, thickness=thickness_point, lineType=pointType)

    #transform the raw results to digest data a mlp can use
    #for the mode parameter, we have two value possible:
    # 0 for 3D mode (default mode)
    # 1 for 2D mode
    #depending on the mode it can create 3D or 2D data
    def process_results(self, mode):
          if len(self.landmarks) == 0:
                  return None
          #step 1
          if mode == 0:
                landmarks = np.array(self.landmarks) 

          elif mode == 1:
                landmarks = np.array(
                    [[lm[0], lm[1]] for lm in self.landmarks],
                    dtype=np.float32
                )
          #step 2
          landmarks -= landmarks[0]
          #step 3
          scale = np.linalg.norm(landmarks[9])
          if scale > 0:
                landmarks /= scale
          #step 4
          landmarks = landmarks.flatten()

          return landmarks

    def create_data(self, file_name_0, file_name_1):
          if cv2.waitKey(1) == ord("a"):
                self.X_0.append(self.process_results(0))
                self.X_1.append(self.process_results(1))
                print("hahahahahahahahahahahhahahah")
          elif cv2.waitKey(1) == ord("z") and len(self.X_1) != 0:
                with open(file_name_0, "wb") as file:
                      np.save(file, np.array(self.X_0))
                with open(file_name_1, "wb") as file:
                      np.save(file, np.array(self.X_1)) 
                print(np.array(self.X_0), np.array(self.X_1))
                self.X_0 = []
                self.X_1 = []
          #for testing purposes
          elif cv2.waitKey(1) == ord("w"):
                with open(file_name_0, "rb") as file:
                      x0 = np.load(file)
                with open(file_name_1, "rb") as file:
                      x1 = np.load(file) 
                print(x0, x1)
          #return self.X_0, self.X_1
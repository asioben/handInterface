import mediapipe as mp
import cv2
import time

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

    #prepare the frame for the hand landmark model
    def get_result(self, landmarker, frame):
          self.frame = frame
          rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
          mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
          timestamp_ms = time.monotonic_ns() // 1000000
          self.result = landmarker.detect_for_video(mp_image, timestamp_ms)

    #draw lines 
    def draw_lines(self, lineInfo, pointInfo):
          if self.result.hand_landmarks:
                  points = []
                  for hand in self.result.hand_landmarks:
                        for i in range(len(hand)):
                              x = int(hand[i].x * SCREEN_WIDTH)
                              y = int(hand[i].y * SCREEN_HEIGHT)
                              points.append((x, y))
                        for i, connection in enumerate(CONNECTIONS):
                              pos1, pos2 = connection
                              color_line, thickness_line, lineType = lineInfo
                              color_point, radius ,thickness_point, pointType = pointInfo
                              self.frame = cv2.line(self.frame, points[pos1], points[pos2], color=color_line, thickness=thickness_line, lineType=lineType)
                              self.frame = cv2.circle(self.frame, points[i], radius, color=color_point, thickness=thickness_point, lineType=pointType)
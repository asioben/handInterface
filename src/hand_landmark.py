import mediapipe as mp
import cv2
import time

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

    def get_result(self, landmarker, frame):
          self.frame = frame
          rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
          mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
          timestamp_ms = time.monotonic_ns() // 1000000
          self.result = landmarker.detect_for_video(mp_image, timestamp_ms)

    def draw_lines(self, color, thickness, lineType):
          if self.result.hand_landmarks:
                  for hand in self.result.hand_landmarks:
                        line = []
                        for i in range(len(hand)):
                              if i % 2 == 0 and i > 0:
                                    print(line)
                                    self.frame = cv2.line(self.frame, line[0], line[1], color=color, thickness=thickness, lineType=lineType)
                                    line = []
                              line.append((int(hand[i].x * 1920), int(hand[i].y * 1080)))
                              print(hand[i].x, hand[i].y)
import mediapipe as mp
import cv2
from camera import Camera
import time

camera_object = Camera()

"""def on_result(result, output_image, timestamp_ms):
    if result.hand_landmarks:
        annoted_image = output_image.numpy_view().copy()
        for hand_landmark in result.hand_landmarks:
             for i in range(len(hand_landmark)):
                  print(hand_landmark[i].x, hand_landmark[i].y, i)

        cv2.imshow("Hand Interface",camera_object.get_frame())
            
        if cv2.waitKey(1) == ord("q"):
                 pass
"""
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="../model/hand_landmarker.task"),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
    #result_callback=on_result
)

with HandLandmarker.create_from_options(options) as landmarker:
        while True:
            frame = camera_object.get_frame()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = time.monotonic_ns() // 1000000
            #landmarker.detect_async(mp_image, timestamp_ms)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if result.hand_landmarks:
                  for hand in result.hand_landmarks:
                        line = []
                        for i in range(len(hand)):
                              if i % 2 == 0 and i > 0:
                                    print(line)
                                    frame = cv2.line(frame, line[0], line[1], color=(200, 0, 0))
                                    line = []
                              line.append((int(hand[i].x * 1920), int(hand[i].y * 1080)))
                              print(hand[i].x, hand[i].y)
                              
            
            cv2.imshow("test", frame)
            #print(cv2.getWindowImageRect("test"))

            if cv2.waitKey(1) & 0xFF == ord("q"):
                  break

camera_object.destroy()


"""class HandLandmark():
    def __init__(self):
        self.BaseOptions = mp.tasks.BaseOptions
        self.HandLandmarker = mp.tasks.vision.HandLandmarker
        self.HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        self.VisionRunningMode = mp.tasks.vision.RunningMode

        self.options = self.HandLandmarkerOptions(
            base_options=self.BaseOptions(model_asset_path="../model/hand_landmarker.task"),
            running_mode=self.VisionRunningMode.LIVE_STREAM,
            num_hands=1,
            result_callback=on_result
        )

def on_result(result, output_image, timestamp_ms):
    annoted_image = output_image.numpy_view().copy()

    for hand_landmarks in result.hand_landmarks:
        drawing_utils.draw_landmarks(
            image=annoted_image,
            landmark_list=hand_landmarks,
            connections=(
                HandLandmarksConnection.HAND_CONNECTIONS
            )
        )
    """
    #cv2.imshow("Hand tracking", annoted_image)
    #print("source")


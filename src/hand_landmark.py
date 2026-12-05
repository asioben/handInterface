import mediapipe as mp
from camera import Camera
import cv2
import time

camera_ = Camera()

def on_result(result, output_image, timestamp_ms):
    if result.hand_landmarks:
        landmarks = result.hand_landmarks[0]

        features = []

        for point in landmarks:
            features.extend([point.x, point.y, point.z])

        print(features)

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
vision_running_mode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="../model/hand_landmarker.task"),
    running_mode=vision_running_mode.LIVE_STREAM,
    num_hands=1,
    result_callback=on_result
)
with HandLandmarker.create_from_options(options) as landmarker:
    while True:
        rgb = cv2.cvtColor(camera_.get_frame(), cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = time.monotonic_ns() // 1000000
        landmarker.detect_async(mp_image, timestamp_ms)
        cv2.imshow("Hand Interface", camera_.get_frame())

        if cv2.waitKey(1) == ord('q'):
            break

    camera_.destroy()
#IM GONNA STOP THERE

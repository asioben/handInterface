import mediapipe as mp

class HandLandmark():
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
    if result.hand_landmarks:
        landmarks = result.hand_landmarks[0]

        features = []

        for point in landmarks:
            features.extend([point.x, point.y, point.z])

        print(features)


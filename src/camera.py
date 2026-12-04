import cv2

class Camera():
    def __init__(self):
        self.capture = cv2.VideoCapture(0)

    def get_frame(self):
        ret, frame = self.capture.read()
        if ret:
            return frame
        else:
            return None
    
    def destroy(self):
        self.capture.release()
        cv2.destroyAllWindows()


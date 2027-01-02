import cv2

#self explanatory...

class Camera():
    def __init__(self):
        self.capture = cv2.VideoCapture(0)

    def get_frame(self, flip=True):
        ret, frame = self.capture.read()
        if flip:
            frame = cv2.flip(frame, 1)
        if ret:
            return frame
        else:
            return None
    
    def destroy(self):
        self.capture.release()
        cv2.destroyAllWindows()


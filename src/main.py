#import pyautogui
from camera import Camera
import cv2

def main():
    """
    pyautogui.moveTo(1000, 500, duration=1)
    pyautogui.click()
    pyautogui.write("Hello", interval=0.5)
    """
    camera_object = Camera()
    while True:
        cv2.imshow("Hand Interface", camera_object.get_frame())

        if cv2.waitKey(1) == ord('q'):
            break

    camera_object.destroy()
    


if __name__ == "__main__":
    main()
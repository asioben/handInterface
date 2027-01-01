import pyautogui

def control(classe, state, relative_movement):
    if classe == 1:
        position = pyautogui.position()
        pyautogui.moveTo(position[0] + relative_movement[0], position[1] + relative_movement[1])
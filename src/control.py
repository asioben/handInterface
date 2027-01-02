import pyautogui
import numpy as np

#
def control(classe, state, relative_movement, direction):
    cur_x, cur_y = pyautogui.position()
    rel_x, rel_y = relative_movement
    """
    if classe != 4:
        return True
    """
    if classe == 1:
        pyautogui.moveTo(cur_x + rel_x, cur_y + rel_y)
    elif classe == 2:
        if state != 2:
            pyautogui.click(cur_x, cur_y)
        elif state == 5 or state == 3 or state == 6 or state == 7:
            pyautogui.hotkey("command", "-")
        else:
            pyautogui.dragTo(cur_x + rel_x, cur_y + rel_y, button="left")
    elif classe == 3:
        if state != 3:
            pyautogui.rightClick(cur_x, cur_y)
    elif classe == 4:
        pyautogui.scroll(direction)
        pass
    elif classe == 5:
        if state == 2:
            pyautogui.hotkey("command", "+")
    elif classe == 6:
        if state != 6:
            pyautogui.hotkey("command", "0")
    elif classe == 0:
       # return False
       pass
    
    return True
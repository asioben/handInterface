import pyautogui
import numpy as np

#DESCRIPTION
#this function is the connection between pyautogui and the movement I mad
#each movement is recognized as a class and give me the ability to control the cursor
#or other interesting things

#PARAMS
#classe is the classe it recognized
#state is the previous class it had, it helps create some command with multiple classe
#relative_movement is the difference in position of the index, helps control cursor or other things such as scroll
#direction give me the direction of the hand, useful to control scroll

#RETURN
#True if it's classe 1 to 7
#False if it's classe 0, it means the program is terminated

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
            """
            if (rel_x > -20 and rel_x < 20) or (rel_y > -20 and rel_y < 20):
                rel_y = 0
                rel_x = 0
            """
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
        if state == 5 and state == 2:
            pyautogui.hotkey("command", "0")
    elif classe == 0:
       return False
    
    return True
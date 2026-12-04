import pyautogui

def main():
    pyautogui.moveTo(1000, 500, duration=1)
    pyautogui.click()
    pyautogui.write("Hello", interval=0.5)


if __name__ == "__main__":
    main()
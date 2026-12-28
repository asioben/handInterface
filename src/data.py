import cv2
import numpy as np


def rotation_augmentation(data, angle):
          points = data.copy()
          pass
    
def translation_augmentation(self):
          pass
    
def scaling_augmentation(self):
          pass
    
def noise_augmentation(self):
          pass

class Data():
    def __init__(self):
        self.frame_counter = 0
        self.X_0 = []
        self.X_1 = []
        self.Y = []
    
    def create_data(self, file_name_0, file_name_1, result_3D, result_2D):
          self.frame_counter += 1
          if cv2.waitKey(1) == ord("a"):
                self.X_0.append(result_3D)
                self.X_1.append(result_2D)
                print(self.frame_counter)
          elif cv2.waitKey(1) == ord("z") and len(self.X_1) != 0:
                with open(file_name_0, "wb") as file:
                      np.save(file, np.array(self.X_0))
                with open(file_name_1, "wb") as file:
                      np.save(file, np.array(self.X_1)) 
                print(np.array(self.X_0), np.array(self.X_1))
                self.X_0 = []
                self.X_1 = []
          #for testing purposes
          elif cv2.waitKey(1) == ord("w"):
                with open(file_name_0, "rb") as file:
                      x0 = np.load(file)
                with open(file_name_1, "rb") as file:
                      x1 = np.load(file) 
                print(self.frame_counter, x0.shape, x1.shape)
          #return self.X_0, self.X_1

    
    def augmentation(self):
          pass
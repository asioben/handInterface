import cv2
import numpy as np

def rotation_augmentation(data, max_angle):
          points = data.copy()
          
          center = points[0, :2].copy() 
          angle = np.radians(np.random.uniform(-max_angle, max_angle))

          Rotation = np.array([
                 [np.cos(angle), -np.sin(angle)],
                 [np.sin(angle), np.cos(angle)]
          ])

          points[:, :2] = (points[:, :2] - center) @ Rotation.T + center

          return points
    
def translation_augmentation(data, translation):
          points = data.copy()

          translation = np.random.uniform(-translation, translation, size=2)
          points[:, :2] += translation

          return points
    
def scaling_augmentation(data, min_scale, max_scale):
          points = data.copy()

          origin = points[0].copy()
          scale = np.random.uniform(min_scale, max_scale)

          return ((points - origin) * scale) + origin
    
def noise_augmentation(data, sigma):
          noise = np.random.normal(0, sigma, data.shape)

          return data + noise

#useful? maybe
def tranform_3D_2D(data):
       shape = data.shape
       data = np.reshape(data, (shape[0], 21, 3 ))
       data = data[:, :, :2]
       data = data.reshape((shape[0], 21 * 2))

       return data

class Data():
    def __init__(self):
        self.frame_counter = 0
        """
        self.X_0 = []
        self.X_1 = []
        """
        self.X = []
        self.Y = []
        self.first_time = True
        self.file_modified = True
    
    def load_data(self, filepath):
          with open(filepath, "rb") as file:
                      self.X = np.load(file)
          """
          with open(file_name_1, "rb") as file:
                      self.X_1 = np.load(file) 
          """
          #print(self.frame_counter, self.X_0.shape, self.X_1.shape)
          return self.X

    def create_data(self, filepath, result_3D):
          if cv2.waitKey(1) == ord("a"):
                self.frame_counter += 1
                self.X.append(result_3D)
                #self.X_1.append(result_2D)
                print(self.frame_counter)

          elif cv2.waitKey(1) == ord("z") and self.first_time:
                with open(filepath, "wb") as file:
                      np.save(file, np.array(self.X))
                
                """
                  with open(file_name_1, "wb") as file:
                      np.save(file, np.array(self.X_1))
                """
               

                print(np.shape(self.X_0), np.shape(self.X_1))
                """
                self.X_0 = []
                self.X_1 = []
                """
                self.X = []
                self.first_time = False
                self.file_modified = True

          #return self.X_0, self.X_1

    
    def augmentation(self, angle, translation, min_scale, max_scale, sigma):
          data = self.X_0.copy()
          augmented_samples = []
          for i in range(500 // 25):
            augmented_data = data
            if np.random.rand() > 0.5:
                 augmented_data = rotation_augmentation(augmented_data, angle)
                
            if np.random.rand() > 0.5:
                 augmented_data = translation_augmentation(augmented_data, translation)

            if np.random.rand() > 0.5:
                 augmented_data = scaling_augmentation(augmented_data, min_scale, max_scale)
                
            if np.random.rand() > 0.5:
                 augmented_data = noise_augmentation(augmented_data, sigma)

            augmented_samples.append(augmented_data)

          self.X = np.concatenate(augmented_samples, axis=0)
          #no need for that
          #self.X_1 = tranform_3D_2D(self.X_0)

          #print(np.shape(self.X_0), np.shape(self.X_1))
          print(np.shape(self.X))
import cv2
import numpy as np
from camera import Camera
from hand_landmark import HandLandmark
import os
import pyautogui
from model import Classifier
import json
import mlp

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
        self.X = []
        self.Y = []
        self.first_time = True
        #self.file_modified = True
    
    def load_data(self, filepath):
          with open(filepath, "rb") as file:
                      self.X = np.load(file)
          #print(self.frame_counter, self.X_0.shape, self.X_1.shape)
          return self.X
    
    def upload_data(self, filepath):
          with open(filepath, "wb") as file:
                      np.save(file, self.X)

          self.X = np.array(self.X)
          shape = np.shape(self.X)
          self.X = []
          return shape

    def create_data(self, result_3D):
          
          self.frame_counter += 1
          self.X.append(result_3D)
          #return self.frame_counter

          """
          elif cv2.waitKey(1
          ) == ord("z") and self.first_time:
                self.upload_data(filepath)

                self.X = []
                self.first_time = False
                #self.file_modified = True
          """

          #return self.X_0, self.X_1

    
    def augmentation(self, angle, translation, min_scale, max_scale, sigma, augmentation_scale):
          data = self.X.copy()
          augmented_samples = []
          for i in range(augmentation_scale):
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

          #print(np.shape(self.X_0), np.shape(self.X_1))
          return np.shape(self.X)

def small_menu():
      print("Small menu for data collection !")
      print("0: Quit")
      print("1: Index up ")
      print("2: Pinch")
      print("3: Pinch and index up")
      print("4: Two fingers together")
      print("5: Two fingers together and thumb")
      print("6: Fist")
      print("7: Everything else")
      print("8: Two fingers up")
      print("9: Train the model")
      print("10: Test the model")
      """
      I create an 9th class to limit the fact that it tries to guess
      something he is not sure of (false positives)
      I would maybe use a confidence treshold
      """

def check_command(input_message, error_message, min_number, max_number):
      command = input(input_message)
      command = command.strip()

      while type(command) == str:
            try:
                  command = int(command)
                  if command < min_number or command > max_number:
                        command = ""
                  else:
                        return command
            except ValueError:
                  print(error_message)
                  command = input(input_message)

def smash_data(filepath, shape, class_size, data_object):
      for i in range(1, class_size + 1):
        filepath = f"../data/file_{i}_training.npy"
        if os.path.exists(filepath) == False:
              return [], []
        y_fill = np.empty(shape)
        
        #print(y_fill)
        if i == 1:
              x = data_object.load_data(filepath)
              y_fill.fill(i)
              y = y_fill
        else:
          if i == class_size:
               y_fill.fill(0)
          else:
               y_fill.fill(i)
          x = np.append(x, data_object.load_data(filepath), axis=0)
          y = np.append(y, y_fill)
        #print(y, np.shape(y))
                
      return x, y
        

#constantes
MODEL_FILE = "../model/3D_model.json"
TESTING_FILE = "../data/test_results.json"

def main():
    hand_landmark_object = HandLandmark()
    
    data_object = Data()
    #classifier_3D = Classifier(True)
    #classifier_3D.get_mlp(model=mlp.download_network(OG_MODEL), name="3D")
    while True:
      X_training = []
      Y_training = []
      X_test = []
      Y_test = []
      small_menu()
      command = check_command("Your command: ", "Must be an integer between 0 and 11", 0, 11)
      #augmentation_scale = 0
      training_size = 0
      testing_size = 0
      filepath_training = ""
      if command == 0:
            break
      if command > 0 and command < 9:
            filepath_training = f"../data/file_{command}_training.npy"
            filepath_testing = f"../data/file_{command}_testing.npy"
            if os.path.exists(filepath_training) == False:
                #augmentation_scale = 600 // 25
                training_size = 25
                testing_size = 5
                data_object.frame_counter = 0
                camera_object = Camera()
                #print(loop)
                with hand_landmark_object.HandLandmarker.create_from_options(hand_landmark_object.options) as landmarker:
                     while True:
                        frame = camera_object.get_frame()
                        hand_landmark_object.get_results(landmarker, frame)
        
                        lineInfo = (0, 0, 0), 5, 0
                        pointInfo = (0, 255, 255), 5, 5, 0
                        hand_landmark_object.draw_lines(lineInfo, pointInfo)
                        result_3D = hand_landmark_object.process_results()
                        if hand_landmark_object.hand:
             
                         if data_object.frame_counter < training_size:
                            if cv2.waitKey(1) == ord("a"):
                                data_object.create_data(result_3D)
                                print("Training:", data_object.frame_counter)

                         elif data_object.frame_counter == training_size:
                            print("Uploaded:", data_object.upload_data(filepath_training))
                            data_object.frame_counter += 1
                            print("Uploading:", data_object.frame_counter)
                            #print("Training collection...")

                         elif data_object.frame_counter - training_size < (testing_size + 1):
                            if cv2.waitKey(1) == ord("a"):
                                data_object.create_data(result_3D)
                                print("Testing:", data_object.frame_counter)

                         elif data_object.frame_counter == (training_size + testing_size + 1):
                            print("Uploaded:", data_object.upload_data(filepath_testing))
                            data_object.frame_counter += 1
                            print("Uploading:", data_object.frame_counter)
                            #print("Testing collection...")

                         elif data_object.frame_counter == (training_size + testing_size + 2) and os.path.exists(filepath_training) and os.path.exists(filepath_testing):
                            #augment training data
                            data_object.load_data(filepath_training)
                            print("Augmented: ", data_object.augmentation(15, 0.1, 0.9, 1.1, 0.003, (600 // 25)))
                            print("Uploaded:", data_object.upload_data(filepath_training))

                            #augment testing data
                            data_object.load_data(filepath_testing)
                            print("Augmented: ", data_object.augmentation(16, 0.15, 0.85, 1.05, 0.0025, (25 // 5)))
                            print("Uploaded:", data_object.upload_data(filepath_testing))
                            data_object.frame_counter += 1000
                            #print("Augmentation...")

                        cv2.imshow("Data Collection", frame)
                        if(data_object.frame_counter > 1000):
                            pyautogui.write("q")
                        if cv2.waitKey(1) == ord('q'):
                           break

                camera_object.destroy()

            else:
                print("Already done !")
        
      elif command == 9:
            X_training, Y_training = smash_data(f"../data/file_{command}_training.npy", (600,), 8, data_object)
            if np.shape(X_training) != (0, ):
                  classifier_3D = Classifier(False)
                  classifier_3D.get_data(X_training, Y_training)
                  classifier_3D.get_mlp(None, size=(63, 64, 32, 8), epoch=16, learning_rate=0.05)
                  classifier_3D.mlp.upload_network(MODEL_FILE)
                  
      #need to investigate this
      #it gives the model a total accuracy of 12.5%, maybe the data are wrong?
      # model seems to work fine 
      # it even perform at its best during the last epoch of his training
      # an accuracy about 98.2%
      elif command == 10:
            X_test, Y_test = smash_data(f"../data/file_{command}_test.npy", (25,), 8, data_object)
            classifier_3D = Classifier(True)
            model = mlp.download_network(MODEL_FILE)
            classifier_3D.get_mlp(model, size=(63, 64, 8), name="Model 3D")
            if np.shape(X_test) != (0, ):
                accuracy, successes, false_positives = classifier_3D.mlp.test(np.reshape(X_test, (4800, 63, 1)), Y_test)
                print("Model accuracy: ", accuracy)
                print("Model successes: ", successes)
                print("Model false_positives: ", false_positives)
                data = {
                      "accuracy": accuracy,
                      "success": successes.tolist(),
                      "false": false_positives.tolist()
                }

                with open(TESTING_FILE, "w") as file:
                      json.dump(data, file)

if __name__ == "__main__":
    main()
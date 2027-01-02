import mlp
import numpy as np

#self explanatory...

class Classifier():
    def __init__(self, trained):
        self.trained = trained

    def get_data(self, X, Y):
        if self.trained == False:
            self.X = X
            self.Y = Y
    
    def get_mlp(self, model, learning_rate=0.01, batch_size=50, epoch=10, size=(63, 64, 2), name="3D"):
        if self.trained:
            self.mlp = model
        else:
            self.trained = True
            self.mlp = mlp.NeuralNetwork(size, name)
            self.mlp.train(self.X, self.Y, learning_rate, batch_size, epoch)

    def get_prediction(self, data):
        output = self.mlp.forward_propagation(data)
        class_ = np.argmax(output)
        #print(output, class_, self.mlp.name)
        return output, class_
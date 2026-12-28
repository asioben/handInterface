import mlp

class Classifier():
    def __init__(self, trained):
        self.trained = trained

    def get_data(self, X, Y):
        self.X = X
        self.Y = Y
    
    def get_mlp(self, model, learning_rate, batch_size, epoch, size, name):
        if self.trained:
            self.mlp = model
        else:
            self.mlp = mlp.NeuralNetwork(size, name)
            self.mlp.train(self.X, self.Y, learning_rate, batch_size, epoch)

    def get_prediction(self, data):
        output = self.mlp.forward_propagation(data)
        print(output)
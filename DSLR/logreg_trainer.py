import numpy as np
from math import log
from DSLR.model import logreg_model
from typing import Literal
    
class logreg_trainer:
    def __init__ (self, x_dataset: np.ndarray, y_dataset: np.ndarray):
        self.x_dataset = np.hstack([x_dataset, np.ones((x_dataset.shape[0], 1))])
        self.y_dataset = y_dataset
        self.thetas = np.zeros(np.shape(self.x_dataset)[1], dtype=float)

    def predict(self, index : int):
        return logreg_model(self.x_dataset[index], self.thetas)

    def loss(self): 
        nb_line = np.shape(self.x_dataset)[0]
        cost = 0
        i = 0
        for i in range(nb_line):
            cost += log(self.predict(i)) * self.y_dataset[i] + log(1-self.predict(i)) * (1 - self.y_dataset[i])
        return (-cost) / nb_line

    def train (self, learning_rate : float):
        nb_lines = np.shape(self.x_dataset)[0]
        nb_features = np.shape(self.x_dataset)[1]
        i_feature = 0
        new_thetas = self.thetas.copy()
        for i_feature in range(nb_features):
            i_line = 0
            errors = 0
            for i_line in range(nb_lines):
                errors += (self.predict(i_line) - self.y_dataset[i_line]) * self.x_dataset[i_line][i_feature] 
            errors = errors / nb_lines
            new_thetas [i_feature] = self.thetas[i_feature] - learning_rate * errors
        self.thetas = new_thetas

    def train_stochastic (self, learning_rate : float):
        nb_lines = np.shape(self.x_dataset)[0]
        nb_features = np.shape(self.x_dataset)[1]
        i_line = 0
        for i_line in range(nb_lines):
            i_feature = 0
            errors = 0
            new_thetas = self.thetas.copy()
            for i_feature in range(nb_features):
                #print(i_line," ",self.predict(i_line))
                errors += (self.predict(i_line) - self.y_dataset[i_line]) * self.x_dataset[i_line][i_feature]
                #print(i_feature, "/", nb_features)
                new_thetas [i_feature] = self.thetas[i_feature] - learning_rate * errors
            self.thetas = new_thetas



        for i_feature in range(nb_features):
            i_line = 0
            errors = 0
            for i_line in range(nb_lines):
                errors += (self.predict(i_line) - self.y_dataset[i_line]) * self.x_dataset[i_line][i_feature] 
                self.thetas [i_feature] = self.thetas[i_feature] - learning_rate * errors

    def launch(self ,learning_rate : float, nb_epochs : int, algorithm : Literal["GD", "SGD"]):
        for _ in range(nb_epochs):
            if algorithm == "GD":
                self.train(learning_rate)
            if algorithm == "SGD":
                self.train_stochastic(learning_rate)
        print(self.thetas)
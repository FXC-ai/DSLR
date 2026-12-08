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

    def train_sgd (self, learning_rate : float):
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

    def train_sgd_mini_batch_16 (self, learning_rate : float):
        nb_lines = np.shape(self.x_dataset)[0]
        nb_features = np.shape(self.x_dataset)[1]
        i_feature = 0
        nb_batch = nb_lines // 16
        
        for i_batch in range (nb_batch):
            new_thetas = self.thetas.copy()
            for i_feature in range(nb_features):
                i_line_start = i_batch * 16
                errors = 0
                for i_line in range(i_line_start, i_line_start + 16):
                    errors += (self.predict(i_line) - self.y_dataset[i_line]) * self.x_dataset[i_line][i_feature] 
                errors = errors / 16
                new_thetas [i_feature] = self.thetas[i_feature] - learning_rate * errors
            self.thetas = new_thetas 

    def train_sgd_fixed_order (self, learning_rate : float):
        nb_lines = np.shape(self.x_dataset)[0]
        nb_features = np.shape(self.x_dataset)[1]
        i_line = 0
        for i_line in range(nb_lines):
            i_feature = 0
            errors = 0
            new_thetas = self.thetas.copy()
            for i_feature in range(nb_features):
                errors = (self.predict(i_line) - self.y_dataset[i_line]) * self.x_dataset[i_line][i_feature]
                new_thetas [i_feature] = self.thetas[i_feature] - learning_rate * errors
            self.thetas = new_thetas

    def launch(self ,learning_rate : float, nb_epochs : int, algorithm : Literal["GD", "GD-MB" ,"SGD"]):
        for _ in range(nb_epochs):
            if algorithm == "GD":
                self.train_sgd(learning_rate)
            if algorithm == "GD-MB":
                self.train_sgd_mini_batch_16(learning_rate)
            if algorithm == "SGD":
                self.train_sgd_fixed_order(learning_rate)
        print(self.thetas)
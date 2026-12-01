import pandas as pd
from math import log
from math import exp
import numpy as np


class logistic_regression_train:
    def __init__ (self, x_train, y_train):
        self.x_train = x_train
        self.y_train = y_train
        self.thetas = np.zeros(np.shape(x_train)[1])

    #def z_score(self):
    #    dataset_features_z = (dataset_features[feature_cols] - dataset_features[feature_cols].mean()) / dataset_features[feature_cols].std()


    def sigmoid (self, value):
        return 1/ (1 + exp(-value))

    def scalar_product(self, x):
        if x.ndim != 1 or self.thetas.ndim !=1 :
            raise TypeError("scalar_product : vectors invalid")
        n_features = np.shape(x)[0]
        n_thetas = np.shape(self.thetas)[0]
        if n_features != n_thetas :
            raise TypeError(f"scalar product: le nombre de features ({n_features}) ne correspond pas au nombre de thetas ({n_thetas})")
        return np.dot(x, self.thetas)

    def predict(self, x):
        return self.sigmoid(self.scalar_product(x))

    def loss(self):
        if self.y_train.ndim != 1 or self.thetas.ndim != 1:
            raise TypeError("loss: invalid vectors")
        n_line_datas = np.shape(self.x_train)[0]
        n_result = np.shape(self.y_train)[0]
        n_features = np.shape(self.x_train)[1]
        n_thetas = np.shape(self.thetas)[0]
        if n_line_datas !=n_result:
            raise TypeError(f"loss: le nombre d observation ({n_line_datas}) ne correspond pas au nombre de prediction ({n_result})")
        if n_features != n_thetas:
            raise ValueError(f"loss: le nombre de features ({n_features}) ne correspond pas au nombre de thetas ({n_thetas})")     
        cost = 0
        i = 0
        for i in range(n_line_datas):
            cost += log(self.predict(self.x_train[i,:])) * self.y_train[i] + log(1-self.predict(self.x_train[i,:])) * (1 - self.y_train[i])
        return (-cost) / n_line_datas

    def train (self, learning_rate):
        if self.y_train.ndim != 1 or self.thetas.ndim != 1:
            raise TypeError("loss: invalid vectors")
        n_line_datas = np.shape(self.x_train)[0]
        n_result = np.shape(self.y_train)[0]
        n_features = np.shape(self.x_train)[1]
        n_thetas = np.shape(self.thetas)[0]
        if n_line_datas !=n_result:
            raise TypeError(f"loss: le nombre d observation ({n_line_datas}) ne correspond pas au nombre de prediction ({n_result})")
        if n_features != n_thetas:
            raise ValueError(f"loss: le nombre de features ({n_features}) ne correspond pas au nombre de thetas ({n_thetas})")   
        # on va s occuper de la mise a jour de chaque theta un par un
        i_features = 0
        for i_features in range(n_features):
            i_line = 0
            errors = 0
            for i_line in range(n_line_datas):
                errors += (self.predict(self.x_train[i_line]) - self.y_train[i_line]) * self.x_train[i_line][i_features] 
            errors = errors / n_line_datas
            self.thetas [i_features] = self.thetas[i_features] - learning_rate * errors
        return self.thetas

    def launch(self):
        for i in range(3000):
            lossii = self.loss()
            self.thetas = self.train(0.01)
            if i % 10 == 0:
                print(i, " : ", lossii)
        np.save("thetas.npy", self.thetas)
        print(self.thetas)


feature_cols = [
        "Arithmancy",
        "Astronomy",
        "Herbology",
        "Defense Against the Dark Arts",
        "Divination",
        "Muggle Studies",
        "Ancient Runes",
        "History of Magic",
        "Transfiguration",
        "Potions",
        "Care of Magical Creatures",
        "Charms",
        "Flying"
    ]

dataset = pd.read_csv('dataset_train.csv').dropna()

dataset_features = dataset[
        [
            "Arithmancy",
            "Astronomy",
            "Herbology",
            "Defense Against the Dark Arts",
            "Divination",
            "Muggle Studies",
            "Ancient Runes",
            "History of Magic",
            "Transfiguration",
            "Potions",
            "Care of Magical Creatures",
            "Charms",
            "Flying"
        ]
    ]

dataset_y = dataset["Hogwarts House"]

mapping = {"Slytherin" : 0, "Gryffindor":0, "Hufflepuff":1, "Ravenclaw":0}
dataset_y = dataset_y.replace(mapping)
dataset_y = dataset_y.to_numpy()

dataset_features_z = (dataset_features[feature_cols] - dataset_features[feature_cols].mean()) / dataset_features[feature_cols].std()
dataset_features_z = dataset_features_z.to_numpy()

lr_train = logistic_regression_train(dataset_features_z, dataset_y)
 

lr_train.launch()



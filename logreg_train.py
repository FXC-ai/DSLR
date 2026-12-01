import pandas as pd
from math import log
from math import exp
import numpy as np

class logistic_regression_train:
    def __init__ (self, x_dataset, y_dataset, features, categories):
        self.categories = categories
        # x_dataset["Best Hand"] = x_dataset["Best Hand"].replace({"Right" : 1, "Left" : 0})
        self.x_train = ((x_dataset[features] - x_dataset[features].mean()) / x_dataset[features].std()).to_numpy()
        self.y_train = dict()
        mapping = dict()
        for category in categories:
            mapping[category] = 0
        for category in categories:
            mapping[category] = 1
            self.y_train[category] = (y_dataset.replace(mapping).to_numpy())
            mapping[category] = 0
        self.thetas = np.zeros(len(features))
        with np.printoptions(precision=2, suppress=True):
            print(self.thetas)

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

    def loss(self, category):
        if self.y_train[category].ndim != 1 or self.thetas.ndim != 1:
            raise TypeError("loss: invalid vectors")
        n_line_datas = np.shape(self.x_train)[0]
        n_result = np.shape(self.y_train[category])[0]
        n_features = np.shape(self.x_train)[1]
        n_thetas = np.shape(self.thetas)[0]
        if n_line_datas !=n_result:
            raise TypeError(f"loss: le nombre d observation ({n_line_datas}) ne correspond pas au nombre de prediction ({n_result})")
        if n_features != n_thetas:
            raise ValueError(f"loss: le nombre de features ({n_features}) ne correspond pas au nombre de thetas ({n_thetas})")     
        cost = 0
        i = 0
        for i in range(n_line_datas):
            cost += log(self.predict(self.x_train[i,:])) * self.y_train[category][i] + log(1-self.predict(self.x_train[i,:])) * (1 - self.y_train[category][i])
        return (-cost) / n_line_datas

    def train (self, learning_rate, category):
        if self.y_train[category].ndim != 1 or self.thetas.ndim != 1:
            raise TypeError("loss: invalid vectors")
        n_line_datas = np.shape(self.x_train)[0]
        n_result = np.shape(self.y_train[category])[0]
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
                errors += (self.predict(self.x_train[i_line]) - self.y_train[category][i_line]) * self.x_train[i_line][i_features] 
            errors = errors / n_line_datas
            self.thetas [i_features] = self.thetas[i_features] - learning_rate * errors
        return self.thetas

    def launch(self):
        for category in self.categories:
            print(category)
            self.thetas = np.zeros(len(features))
            lossii = 1
            i = 0
            while lossii > 0.13:
                self.thetas = self.train(0.01, category)
                if i % 100 == 0:
                    lossii = self.loss(category)
                    print(i, " : ", lossii)
                i+=1
            print(self.thetas)
            np.save(f"thetas_{category}.npy", self.thetas)



features = [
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
        "Flying",
    ]

categories = ["Hufflepuff", "Slytherin", "Gryffindor", "Ravenclaw"]

dataset = pd.read_csv('dataset_train.csv').dropna()

x_dataset = dataset[features]

y_dataset = dataset["Hogwarts House"]

lr_train = logistic_regression_train(x_dataset, y_dataset, features, categories)
 
lr_train.launch()




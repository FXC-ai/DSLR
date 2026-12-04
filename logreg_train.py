import pandas as pd
from math import log
import numpy as np
import pickle
from model import logreg_model
from Transformer import Transformer
from logreg_predict import Logreg_predict

np.set_printoptions(linewidth=np.inf, threshold=np.inf, suppress=True)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None) 

class Logreg_train:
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

    def launch(self ,learning_rate : float, iterations : int):
        for _ in range(iterations):
            self.train(learning_rate)
        print(self.thetas)

            #np.save(f"thetas_{category}.npy", self.thetas)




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


#print ("Chargement des données d'entraînement :")
train_df = pd.read_csv('dataset_train.csv')

#print ("Separation du dataframe en données d'entrainement et données de test")

x_train_dataframe = train_df[features]
y_train_dataframe = train_df["Hogwarts House"]

transformer = Transformer(features)
transformer.initialize(x_train_dataframe)

print(type(transformer.means))
print(transformer.stds)

x_train_dataframe_n = transformer.z_score(x_train_dataframe)

y_train_dataframe_hufflepuff = y_train_dataframe.map({"Hufflepuff": 1, "Gryffindor": 0, "Ravenclaw": 0, "Slytherin": 0})
y_train_dataframe_gryffindor = y_train_dataframe.map({"Hufflepuff": 0, "Gryffindor": 1, "Ravenclaw": 0, "Slytherin": 0})
y_train_dataframe_ravenclaw  = y_train_dataframe.map({"Hufflepuff": 0, "Gryffindor": 0, "Ravenclaw": 1, "Slytherin": 0})
y_train_dataframe_slytherin  = y_train_dataframe.map({"Hufflepuff": 0, "Gryffindor": 0, "Ravenclaw": 0, "Slytherin": 1})

#print("Entrainement du modele :")
lr_gryf = Logreg_train(x_train_dataframe_n.to_numpy(), y_train_dataframe_gryffindor.to_numpy())
lr_rave = Logreg_train(x_train_dataframe_n.to_numpy(), y_train_dataframe_ravenclaw.to_numpy())
lr_huff = Logreg_train(x_train_dataframe_n.to_numpy(), y_train_dataframe_hufflepuff.to_numpy())
lr_slyt = Logreg_train(x_train_dataframe_n.to_numpy(), y_train_dataframe_slytherin.to_numpy())

lr_gryf.launch(0.01, 1)
lr_rave.launch(0.01, 1)
lr_huff.launch(0.01, 1)
lr_slyt.launch(0.01, 1)
thetas = {"Hufflepuff" : lr_huff.thetas,  "Gryffindor": lr_gryf.thetas, "Ravenclaw": lr_rave.thetas, "Slytherin": lr_slyt.thetas}

payload = {
        "transfomer" : {
            "means" : transformer.means,
            "std" : transformer.stds
        },
        "weight" : {
            "Hufflepuff" : lr_huff.thetas,
            "Gryffindor": lr_gryf.thetas,
            "Ravenclaw": lr_rave.thetas,
            "Slytherin": lr_slyt.thetas
        }
    
    }


with open("weight.pkl", "wb") as f:
    pickle.dump(payload, f)
#print("Prediction du modele")
dict_y_test = {
        "Hufflupuff" : y_train_dataframe_hufflepuff.to_numpy,
        "Gryffindor": y_train_dataframe_gryffindor.to_numpy,
        "Ravenclaw": y_train_dataframe_ravenclaw.to_numpy,
        "Slytherin": y_train_dataframe_slytherin.to_numpy
    }


x_test_dataframe = pd.read_csv('dataset_test.csv')[features]
x_test_dataframe_n = transformer.z_score(x_test_dataframe)

#print(x_test_dataframe_n)

y_test_dataframe = pd.read_csv('verite.csv')["Hogwarts House"]
#print(y_test_dataframe)

predictor = Logreg_predict(x_test_dataframe_n.to_numpy(), dict_y_test, thetas, categories)

predictor.multi_class_predict_all()






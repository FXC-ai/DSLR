import pandas as pd
from math import log
from math import exp
import numpy as np

np.set_printoptions(linewidth=np.inf, threshold=np.inf, suppress=True)

pd.set_option('display.max_columns', None)
pd.set_option('display.width', None) 

class Transformer:
    def __init__(self, x_dataset, features):
        self.features = features
        self.mean = x_dataset[features].mean()
        self.std = x_dataset[features].std()

    def z_score(self, dataset):
        standardized = ((dataset[self.features] - self.mean[self.features]) / self.std[self.features])
        return standardized.fillna(0)

class logistic_regression_train:
    def __init__ (self, x_dataset: np.ndarray, y_dataset: np.ndarray):
        self.x_dataset = np.hstack([x_dataset, np.ones((x_dataset.shape[0], 1))])
        self.y_dataset = y_dataset
        self.thetas = np.zeros(np.shape(self.x_dataset)[1], dtype=float) #ATTENTION !!! FLOAT EST IL VRAIMENT ADAPTE ?!
        #print(self.x_dataset, np.shape(self.x_dataset))
        #print(self.thetas)

    def tethas (self):
        return self.thetas

    def sigmoid (self, value):
        return 1/ (1 + exp(-value))

    def scalar_product(self, index):
        return np.dot(self.x_dataset[index], self.thetas)

    def predict(self, index):
        return self.sigmoid(self.scalar_product(index))

    def loss(self):
        nb_line = np.shape(self.x_dataset)[0]
        cost = 0
        i = 0
        for i in range(nb_line):
            cost += log(self.predict(i)) * self.y_dataset[i] + log(1-self.predict(i)) * (1 - self.y_dataset[i])
        return (-cost) / nb_line

    def train (self, learning_rate):
        #print(self.thetas)
        # on va s occuper de la mise a jour de chaque theta un par un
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
        #print(self.thetas)

    def launch(self):
        print("cost = ",self.loss())
        #i = 0
        for i in range(1000):
            self.train(0.01)
            if i % 100 == 0:
                print("cost = ",self.loss())
        print(self.thetas)

            #np.save(f"thetas_{category}.npy", self.thetas)

class Predictor:
    def __init__(self, x_dataset: np.ndarray, y_datasets: dict[str, np.ndarray], thetas : dict[str, np.ndarray], categories : list, y_dataset_truth):
        self.x_dataset = np.hstack([x_dataset, np.ones((x_dataset.shape[0], 1))])
        self.y_dataset = y_datasets
        self.thetas = thetas
        self.categories = categories
        self.y_dataset_truth = y_dataset_truth
        print(self.y_dataset_truth.iloc[0])
        
    def sigmoid (self, value):
        return 1/ (1 + exp(-value))

    def scalar_product(self, index, category):
        return np.dot(self.x_dataset[index], self.thetas[category])

    def predict(self, index, category):
        return self.sigmoid(self.scalar_product(index, category))

    def multi_class_predict(self, index):
        result = {"Hufflepuff" : 0, "Gryffindor" : 0, "Ravenclaw" : 0, "Slytherin" : 0}
        for category in self.categories :
            result[category] = self.predict(index, category)
        prediction = max(result, key=result.get)
        if (prediction != self.y_dataset_truth.iloc[index]):
            print(result, " => ", prediction, self.y_dataset_truth.iloc[index])
        return prediction

    def multi_class_predict_all(self):
        predictions = list()
        for i in range(np.shape(self.x_dataset)[0]):
            predictions.append(self.multi_class_predict(i))
        result = pd.Series(predictions);
        result.to_csv("result.csv")
        return pd.Series(predictions)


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
        #"Bias"
    ]

categories = ["Hufflepuff", "Slytherin", "Gryffindor", "Ravenclaw"]


print ("Chargement des données d'entraînement :")
train_df = pd.read_csv('dataset_train.csv')

print ("Separation du dataframe en données d'entrainement et données de test")

x_train_dataframe = train_df[features]
y_train_dataframe = train_df["Hogwarts House"]

transformer = Transformer(x_train_dataframe, features)

x_train_dataframe_n = transformer.z_score(x_train_dataframe)

y_train_dataframe_hufflepuff = y_train_dataframe.map({"Hufflepuff": 1, "Gryffindor": 0, "Ravenclaw": 0, "Slytherin": 0})
y_train_dataframe_gryffindor = y_train_dataframe.map({"Hufflepuff": 0, "Gryffindor": 1, "Ravenclaw": 0, "Slytherin": 0})
y_train_dataframe_ravenclaw  = y_train_dataframe.map({"Hufflepuff": 0, "Gryffindor": 0, "Ravenclaw": 1, "Slytherin": 0})
y_train_dataframe_slytherin  = y_train_dataframe.map({"Hufflepuff": 0, "Gryffindor": 0, "Ravenclaw": 0, "Slytherin": 1})

print("Entrainement du modele :")
lr_gryf = logistic_regression_train(x_train_dataframe_n.to_numpy(), y_train_dataframe_gryffindor.to_numpy())
lr_rave = logistic_regression_train(x_train_dataframe_n.to_numpy(), y_train_dataframe_ravenclaw.to_numpy())
lr_huff = logistic_regression_train(x_train_dataframe_n.to_numpy(), y_train_dataframe_hufflepuff.to_numpy())
lr_slyt = logistic_regression_train(x_train_dataframe_n.to_numpy(), y_train_dataframe_slytherin.to_numpy())

lr_gryf.launch()
lr_rave.launch()
lr_huff.launch()
lr_slyt.launch()
thetas = {"Hufflepuff" : lr_huff.thetas,  "Gryffindor": lr_gryf.thetas, "Ravenclaw": lr_rave.thetas, "Slytherin": lr_slyt.thetas}


print("Prediction du modele")
dict_y_test = {
        "Hufflupuff" : y_train_dataframe_hufflepuff.to_numpy,
        "Gryffindor": y_train_dataframe_gryffindor.to_numpy,
        "Ravenclaw": y_train_dataframe_ravenclaw.to_numpy,
        "Slytherin": y_train_dataframe_slytherin.to_numpy
    }


x_test_dataframe = pd.read_csv('dataset_test.csv')[features]
x_test_dataframe_n = transformer.z_score(x_test_dataframe)

print(x_test_dataframe_n)

y_test_dataframe = pd.read_csv('verite.csv')["Hogwarts House"]
print(y_test_dataframe)

predictor = Predictor(x_test_dataframe_n.to_numpy(), dict_y_test, thetas, categories, y_test_dataframe)

predictor.multi_class_predict_all()






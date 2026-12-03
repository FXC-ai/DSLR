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
        for i_feature in range(nb_features):
            i_line = 0
            errors = 0
            for i_line in range(nb_lines):
                errors += (self.predict(i_line) - self.y_dataset[i_line]) * self.x_dataset[i_line][i_feature] 
            errors = errors / nb_lines
            self.thetas [i_feature] = self.thetas[i_feature] - learning_rate * errors
        #print(self.thetas)

    def launch(self):
        i = 0
        for i in range(10):
            self.train(0.01)
            if i % 100 == 0:
                lossii = self.loss()
                print(i, " : ", lossii)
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
dataset = pd.read_csv('dataset_train.csv')
#print(dataset[dataset.isna().any(axis=1)])
#print(dataset[features])

#dataset[features] = dataset[features].fillna(dataset[features].mean())



print ("Separation du dataframe en donnéés d'entrainement et données de test")
train_df = dataset.sample(frac=0.8)
test_df = dataset.drop(train_df.index)

""" limite = int(len(dataset) * 0.9)
train_df = dataset.iloc[:limite]
test_df = dataset.iloc[limite:]  """

x_train_dataframe = train_df[features]
y_train_dataframe = train_df["Hogwarts House"]
x_test_dataframe = test_df[features]
y_test_dataframe = test_df["Hogwarts House"]


#print(x_train_dataframe)
transformer = Transformer(x_train_dataframe, features)
x_train_dataframe_n = transformer.z_score(x_train_dataframe)
x_test_dataframe_n = transformer.z_score(x_test_dataframe)


# Ajoute le biais !!!!
#print(x_train_dataframe_n[(x_train_dataframe_n == 0).any(axis=1)])
#print(x_train_dataframe_n)
#print(x_test_dataframe_n)

#print(y_train_dataframe)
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

"""
gryf_thetas = [-0.21651091,  0.1579153,  -0.77351336, -0.14955783,  0.24225221, -0.08634244,  0.71215206, -0.75829603, -0.88733408, -0.16625307,  0.01625553, -0.36956145,  0.79708321, -1.90144511]
rave_thetas = [ 0.2058112,  -0.64861985,  0.45521078,  0.62022082,  0.36816171,  1.14541339,  0.92202609,  0.03267064,  0.09883406,  0.02702641,  0.01257585,  0.95976834,  0.03340098, -1.53188955]
huff_thetas = [ 0.14031333,  1.05556853,  1.03370573, -1.06672843,  0.51761333, -0.66072376, -1.1293734,   0.64368164,  0.61207895, -0.33418763, -0.05887642, -0.05828009, -0.44519116, -1.17929218]
slyt_thetas = [-0.05348263, -0.57339484, -0.74251821,  0.60141111, -1.19098558, -0.37698692, -0.49942884,  0.05832271,  0.16394707,  0.47556503,  0.01526918, -0.57319777, -0.3997995,  -2.11516885]

thetas = {"Hufflepuff" : np.array(huff_thetas),  "Gryffindor": np.array(gryf_thetas), "Ravenclaw": np.array(rave_thetas), "Slytherin": np.array(slyt_thetas)}

"""

print("Prediction du modele")
dict_y_test = {
        "Hufflupuff" : y_train_dataframe_hufflepuff.to_numpy,
        "Gryffindor": y_train_dataframe_gryffindor.to_numpy,
        "Ravenclaw": y_train_dataframe_ravenclaw.to_numpy,
        "Slytherin": y_train_dataframe_slytherin.to_numpy
    }

predictor = Predictor(x_test_dataframe_n.to_numpy(), dict_y_test, thetas, categories, y_test_dataframe)

predictor.multi_class_predict_all()

# lr_train.launch()




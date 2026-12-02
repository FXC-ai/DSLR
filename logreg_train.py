import pandas as pd
from math import log
from math import exp
import numpy as np

pd.set_option('display.max_columns', None)
pd.set_option('display.width', None) 


class logistic_regression_train:
    def __init__ (self, x_dataset, y_dataset, features, categories):
        self.categories = categories
        
        # x_dataset["Best Hand"] = x_dataset["Best Hand"].replace({"Right" : 1, "Left" : 0})
        x_dataframe = ((x_dataset[features] - x_dataset[features].mean()) / x_dataset[features].std())
        x_dataframe["Bias"] = 1
        features.append("Bias")
        self.x_train = x_dataframe.to_numpy()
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
            print("Initialisation ", self.thetas)
        print(self.x_train)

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
            for i in range(3000):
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
        #"Bias"
    ]

categories = ["Hufflepuff", "Slytherin", "Gryffindor", "Ravenclaw"]


print ("Chargement des données d'entraînement :")
dataset = pd.read_csv('dataset_train.csv')
print(dataset[dataset.isna().any(axis=1)])


print ("Préprocessing : Nan sont remplacés par la moyenne de la colonne")
dataset[features] = dataset[features].fillna(dataset[features].mean())



print ("Separation du dataframe en donnéés d'entrainement et données de test")
#train_df = dataset.sample(frac=0.8)
#test_df = dataset.drop(train_df.index)

limite = int(len(dataset) * 0.8)
train_df = dataset.iloc[:limite]
test_df = dataset.iloc[limite:] 

x_train_dataframe = train_df[features]
y_train_dataframe = train_df["Hogwarts House"]
x_test_dataframe = test_df[features]
y_test_dataframe = test_df["Hogwarts House"]

class Transformer:
    def __init__(self, x_dataset, features):
        self.features = features
        self.mean = x_dataset[features].mean()
        self.std = x_dataset[features].std()

    def z_score(self, dataset):
        return ((dataset[self.features] - self.mean[self.features]) / self.std[self.features])
        

#print(x_train_dataframe)
transformer = Transformer(dataset, features)
x_train_dataframe_n = transformer.z_score(x_train_dataframe)
x_test_dataframe_n = transformer.z_score(x_test_dataframe)

#print(x_train_dataframe_n[(x_train_dataframe_n == 0).any(axis=1)])
#print(x_train_dataframe_n)
#print(x_test_dataframe_n)

print(y_train_dataframe)
y_train_dataframe_hufflepuff = y_train_dataframe.map({"Hufflepuff": 1, "Gryffindor": 0, "Ravenclaw": 0, "Slytherin": 0})
y_train_dataframe_gryffindor = y_train_dataframe.map({"Hufflepuff": 0, "Gryffindor": 1, "Ravenclaw": 0, "Slytherin": 0})
y_train_dataframe_ravenclaw = y_train_dataframe.map({"Hufflepuff": 0, "Gryffindor": 0, "Ravenclaw": 1, "Slytherin": 0})
y_train_dataframe_slytherin = y_train_dataframe.map({"Hufflepuff": 0, "Gryffindor": 0, "Ravenclaw": 0, "Slytherin": 1})







#dataset["Bias"] = 1






#lr_train = logistic_regression_train(x_dataset, y_dataset, features, categories)
 
# lr_train.launch()




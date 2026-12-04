import numpy as np
import pandas as pd
from model import logreg_model
from Transformer import Transformer
import pickle

np.set_printoptions(linewidth=np.inf, suppress=True)


class Logreg_predict:
    def __init__(self, x_dataset: np.ndarray, thetas : dict[str, np.ndarray], categories : list):
        self.x_dataset = np.hstack([x_dataset, np.ones((x_dataset.shape[0], 1))])
        self.thetas = thetas
        self.categories = categories
        
    def predict(self, index, category):
        return  logreg_model(self.x_dataset[index], self.thetas[category])

    def multi_class_predict(self, index):
        result = {category : 0 for category in self.categories}
        for category in self.categories :
            result[category] = self.predict(index, category)
        prediction = max(result, key=result.get)
        return prediction

    def multi_class_predict_all(self):
        predictions = list()
        for i in range(np.shape(self.x_dataset)[0]):
            predictions.append(self.multi_class_predict(i))
        result = pd.Series(predictions)
        result.to_csv("houses.csv")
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
    ]

categories = ["Hufflepuff", "Slytherin", "Gryffindor", "Ravenclaw"]

x_test_dataframe = pd.read_csv('dataset_test.csv')[features]


with open("weight.pkl", "rb") as f:
    payload = pickle.load(f)


transformer = Transformer(features)
transformer.load(payload["stats"]["means"], payload["stats"]["stds"])
x_test_dataframe_n = transformer.z_score(x_test_dataframe).to_numpy()

#print (x_test_dataframe_n)

print(type(payload["weights"]["Hufflepuff"]))




logreg_predict = Logreg_predict(x_test_dataframe_n, payload["weights"], categories)

logreg_predict.multi_class_predict_all()
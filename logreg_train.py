import pandas as pd
from math import log
import numpy as np
import pickle
from DSLR.model import logreg_model
from DSLR.logreg_trainer import logreg_trainer
from DSLR.Transformer import Transformer
import argparse

parser = argparse.ArgumentParser(description="Training program for the sorting hat.")
parser.add_argument("filename", help="File containing training dataset.")
parser.add_argument(
    "-a", "--algorithm",
    choices=["GD", "GD-MB", "SGD"],
    default="GD",
    help="Choose a training algorithm (GD : Gradient Descente, GB-MB : Mini Batch Gradient Descent, SGD : Stcochastic Gradient Descent)"
)

args = parser.parse_args()

print(f"Algrorithm : {args.algorithm}")

train_df = pd.read_csv(args.filename)

features = [
        "Arithmancy",
        "Astronomy",
        "Herbology",
        #"Defense Against the Dark Arts",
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

categories = ["Hufflepuff", "Gryffindor", "Ravenclaw", "Slytherin"]

learning_rate = 0.01

x_train_dataframe = train_df[features]
y_train_dataframe = train_df["Hogwarts House"]

transformer = Transformer(features)
transformer.initialize(x_train_dataframe)

x_train_dataframe_n = transformer.z_score(x_train_dataframe)

weights = dict()
for house in categories:
    mask = {category : 1 if house==category else 0 for category in categories}
    current_y_train_dataframe = y_train_dataframe.map(mask)
    lr = logreg_trainer(x_train_dataframe_n.to_numpy(), current_y_train_dataframe.to_numpy())
    lr.launch(learning_rate, 1, args.algorithm)
    weights[house] = lr.thetas

payload = {
    "stats" :
        {
            "means" : transformer.means,
            "stds" : transformer.stds
        },
    "weights" : weights
}

with open("weights.pkl", "wb") as f:
    pickle.dump(payload, f)


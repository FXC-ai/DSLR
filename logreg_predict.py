import numpy as np
import pandas as pd
from DSLR.model import logreg_model
from DSLR.logreg_predictor import logreg_predictor
from DSLR.Transformer import Transformer
import pickle
import argparse

np.set_printoptions(linewidth=np.inf, suppress=True)

parser = argparse.ArgumentParser(description="Prediction program for the sorting hat.")
parser.add_argument("filename", help="File containing training dataset.")
parser.add_argument("weights", help="File containing the weights of the model")
args = parser.parse_args()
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

categories = ["Hufflepuff", "Slytherin", "Gryffindor", "Ravenclaw"]

x_test_dataframe = pd.read_csv(args.filename)[features]

with open(args.weights, "rb") as f:
    payload = pickle.load(f)

transformer = Transformer(features)
transformer.load(payload["stats"]["means"], payload["stats"]["stds"])
x_test_dataframe_n = transformer.z_score(x_test_dataframe).to_numpy()

logreg_predict = logreg_predictor(x_test_dataframe_n, payload["weights"], categories)

logreg_predict.multi_class_predict_all()
import pandas as pd
from math import log
import numpy as np
import pickle
from DSLR.model import logreg_model
from DSLR.logreg_trainer import logreg_trainer
from Transformer import Transformer
import argparse

np.set_printoptions(linewidth=np.inf, suppress=True)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None) 

parser = argparse.ArgumentParser(description="Training program for the sorting hat.")
parser.add_argument("filename", help="File containing training dataset.")
args = parser.parse_args()
train_df = pd.read_csv(args.filename)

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

categories = {"Hufflepuff": 0, "Gryffindor": 0, "Ravenclaw": 0, "Slytherin": 0}

x_train_dataframe = train_df[features]
y_train_dataframe = train_df["Hogwarts House"]

transformer = Transformer(features)
transformer.initialize(x_train_dataframe)

x_train_dataframe_n = transformer.z_score(x_train_dataframe)

y_train_dataframe_hufflepuff = y_train_dataframe.map({"Hufflepuff": 1, "Gryffindor": 0, "Ravenclaw": 0, "Slytherin": 0})
y_train_dataframe_gryffindor = y_train_dataframe.map({"Hufflepuff": 0, "Gryffindor": 1, "Ravenclaw": 0, "Slytherin": 0})
y_train_dataframe_ravenclaw  = y_train_dataframe.map({"Hufflepuff": 0, "Gryffindor": 0, "Ravenclaw": 1, "Slytherin": 0})
y_train_dataframe_slytherin  = y_train_dataframe.map({"Hufflepuff": 0, "Gryffindor": 0, "Ravenclaw": 0, "Slytherin": 1})

#print("Entrainement du modele :")
lr_gryf = logreg_trainer(x_train_dataframe_n.to_numpy(), y_train_dataframe_gryffindor.to_numpy())
lr_rave = logreg_trainer(x_train_dataframe_n.to_numpy(), y_train_dataframe_ravenclaw.to_numpy())
lr_huff = logreg_trainer(x_train_dataframe_n.to_numpy(), y_train_dataframe_hufflepuff.to_numpy())
lr_slyt = logreg_trainer(x_train_dataframe_n.to_numpy(), y_train_dataframe_slytherin.to_numpy())

lr_gryf.launch(0.01, 1)
lr_rave.launch(0.01, 1)
lr_huff.launch(0.01, 1)
lr_slyt.launch(0.01, 1)

thetas = {
        "Hufflepuff" : lr_huff.thetas,
        "Gryffindor": lr_gryf.thetas,
        "Ravenclaw": lr_rave.thetas,
        "Slytherin": lr_slyt.thetas
    }

payload = {
    "stats" :
        {
            "means" : transformer.means,
            "stds" : transformer.stds
        },
    "weights" : thetas
}

with open("weight.pkl", "wb") as f:
    pickle.dump(payload, f)


import pandas as pd
from math import log
import numpy as np
import pickle
from DSLR.logreg_trainer import logreg_trainer
from DSLR.Transformer import Transformer
import argparse


np.set_printoptions(linewidth=np.inf)

parser = argparse.ArgumentParser(description="Training program for the sorting hat.")
parser.add_argument("filename", help="File containing training dataset.")
parser.add_argument(
    "-a", "--algorithm",
    choices=["GD", "MB-GD", "SGD"],
    default="GD",
    help="Choose a training algorithm (GD : Gradient Descente, MB-GD : Mini Batch Gradient Descent, SGD : Stcochastic Gradient Descent)"
)

args = parser.parse_args()

print(f"Algrorithm : {args.algorithm}")

try :
    train_df = pd.read_csv(args.filename)
except Exception as e:
    print("The file can not be used for the training session.")
    print(type(e).__name__, " ", str(e))
    exit()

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

try :
    x_train_dataframe = train_df[features]
    y_train_dataframe = train_df["Hogwarts House"]
except Exception as e :
    print("The features of the training set are not the expected ones.")
    print(type(e).__name__, " ", str(e))
    exit()

try :
    transformer = Transformer(features)
    transformer.initialize(x_train_dataframe)
    x_train_dataframe_n = transformer.z_score(x_train_dataframe)
except Exception as e :
    print("Data preprocessing failed.")
    print(type(e).__name__, " ", str(e))
    exit()

weights = dict()

try :
    for house in categories:
        mask = {category : 1 if house==category else 0 for category in categories}
        current_y_train_dataframe = y_train_dataframe.map(mask)
        lr = logreg_trainer(x_train_dataframe_n.to_numpy(), current_y_train_dataframe.to_numpy())
        lr.launch(learning_rate, 5, args.algorithm)
        weights[house] = lr.thetas
except Exception as e :
    print("Training attempt failed.")
    print(type(e).__name__, " ", str(e))
    exit()

payload = {
    "stats" :
        {
            "means" : transformer.means,
            "stds" : transformer.stds
        },
    "weights" : weights
}

try :
    with open("weights.pkl", "wb") as f:
        pickle.dump(payload, f)
except Exception as e:
    print("Impossible to save weights in wights.pkl.")
    print(type(e).__name__, " ", str(e))
    exit()


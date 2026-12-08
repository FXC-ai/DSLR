import numpy as np
import pandas as pd
import pickle
import argparse
from DSLR.logreg_predictor import logreg_predictor
from DSLR.Transformer import Transformer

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

try :
    x_test_dataframe = pd.read_csv(args.filename)[features]
except Exception as e:
    print("The file can not be used for the prediction session.")
    print(type(e).__name__, " ", str(e))
    exit()

try :
    with open(args.weights, "rb") as f:
        payload = pickle.load(f)
    for key, value in payload["weights"].items():
        print(key, " ", value)
except Exception as e:
    print(f"Impossible to load weights from {args.weights}")
    print(type(e).__name__, " ", str(e))
    exit()

try :
    transformer = Transformer(features)
    transformer.load(payload["stats"]["means"], payload["stats"]["stds"])
    x_test_dataframe_n = transformer.z_score(x_test_dataframe).to_numpy()
except Exception as e :
    print("Data preprocessing failed.")
    print(type(e).__name__, " ", str(e))
    exit()

try :
    logreg_predict = logreg_predictor(x_test_dataframe_n, payload["weights"], categories)
    logreg_predict.multi_class_predict_all()
    print("houses.csv created.")
except Exception as e:
    print("Prediction attempt failed.")
    print(type(e).__name__, " ", str(e))
    exit()
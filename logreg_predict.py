import pandas as pd
from math import log
from math import exp
import numpy as np

def sigmoid (x):
    return 1/ (1 + exp(-x))

def scalar_product(data, thetas):
    if data.ndim != 1 or thetas.ndim !=1 :
        raise TypeError("scalar_product : vectors invalid")
    n_features = np.shape(data)[0]
    n_thetas = np.shape(thetas)[0]

    if n_features != n_thetas :
        raise TypeError(f"scalar product: le nombre de features ({n_features}) ne correspond pas au nombre de thetas ({n_thetas})")
    return np.dot(data, thetas)

def predict(data, thetas):
    return sigmoid(scalar_product(data, thetas))


thetas_gryf = np.load("thetas_Gryffindor.npy")
thetas_huff = np.load("thetas_Hufflepuff.npy")
thetas_rave = np.load("thetas_Ravenclaw.npy")
thetas_slyt = np.load("thetas_Slytherin.npy")

feature_cols = [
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
        "Flying"
    ]

def result_test_set():
    dataset = pd.read_csv('dataset_test.csv')
    dataset_features = dataset[feature_cols]
    dataset_features_z = (dataset_features[feature_cols] - dataset_features[feature_cols].mean()) / dataset_features[feature_cols].std()
    dataset_features_z = dataset_features_z.to_numpy()

    predictions = list()
    for student in dataset_features_z:
        r_gryf = predict(student, thetas_gryf)
        r_slyt = predict(student, thetas_slyt)
        r_rave = predict(student, thetas_rave)
        r_huff = predict(student, thetas_huff)

        result = {"Hufflepuff" : r_huff, "Gryffindor" : r_gryf, "Ravenclaw" : r_rave, "Slytherin" : r_slyt}

        predictions.append(max(result, key=result.get))
    
    df = pd.DataFrame(predictions, columns=["Hogwarts House"])
    df.to_csv("result.csv")


def result_train_set():
    dataset = pd.read_csv('dataset_train.csv').dropna()
    dataset_features = dataset[feature_cols]
    dataset_features_z = (dataset_features[feature_cols] - dataset_features[feature_cols].mean()) / dataset_features[feature_cols].std()
    dataset_features_z = dataset_features_z.to_numpy()

    i = 0
    yes = 0
    for student in dataset_features_z:
        r_gryf = predict(student, thetas_gryf)
        r_slyt = predict(student, thetas_slyt)
        r_rave = predict(student, thetas_rave)
        r_huff = predict(student, thetas_huff)

        result = {"Hufflepuff" : r_huff, "Gryffindor" : r_gryf, "Ravenclaw" : r_rave, "Slytherin" : r_slyt}
        if(max(result, key=result.get) == dataset.iloc[i, dataset.columns.get_loc('Hogwarts House')]):
            yes += 1
        print(max(result, key=result.get), " ", dataset.iloc[i, dataset.columns.get_loc('Hogwarts House')])
        i+=1

    print(yes/i)




result_test_set()
result_train_set()


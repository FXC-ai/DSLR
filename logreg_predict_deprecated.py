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

#thetas_slyt = np.array([0.12690579339417052, -1.221697407929261, -1.5071499773514077, 1.2447609005617544, -3.2485270977865177, -0.2784235610456352, -1.4231178828872995, 0.0014212108726601562, 0.9547730370924982, 0.8213766128472579, -0.0023780326830891716, -1.4877920031970115])

#thetas_gryf = np.array([-0.7033140350400108, 0.30982939564532147, -1.9693689180024496, -0.2211884350083349, 1.0995614750833889, -0.5765745968581033, 2.0086408701977536, -1.9733467953073098, -2.7022319977671434, -0.483436222036008, -0.0880326436275293, -0.7744771196056364])

#thetas_huff = np.array([0.3201295442187344, 1.5116181475728525, 1.5333915991138436, -1.550260374080417, 0.5256187058366738, -0.6985814131299632, -1.9718004752054967, 1.1705925193539062, 0.9590178740651443, -0.4487017585801911, -0.02923769856655052, -0.06409058067121215])

#thetas_rave = np.array([0.3806892750673298, -0.8333334055586836, 0.7350964670029804, 0.8544324766130346, 0.3724744166911146, 2.038058657228398, 1.4114134004301016, -0.026649448948035486, 0.15529866972067355, 0.08518884869588736, 0.03245207105934404, 1.43148272603969])


print(
    f"Gryffindor : {thetas_gryf}",
    f"Hufflepuff : {thetas_huff}",
    f"Ravenclaw  : {thetas_rave}",
    f"Slytherin  : {thetas_slyt}",
    sep="\n"
)


feature_cols = [

        "Astronomy",
        "Herbology",
        "Defense Against the Dark Arts",
        "Divination",
        "Muggle Studies",
        "Ancient Runes",
        "History of Magic",
        "Transfiguration",
        "Potions",

        "Charms",
        "Flying",
    ]




def result_test_set():
    dataset_train = pd.read_csv('dataset_train.csv')
    dataset_train = dataset_train.fillna(dataset_train[feature_cols].mean())
    dataset = pd.read_csv('dataset_test.csv').fillna(0)

    dataset_features = dataset[feature_cols]
    dataset_features_z = (dataset_features[feature_cols] - dataset_train[feature_cols].mean()) / dataset_train[feature_cols].std()
    dataset_features_z["Bias"] = 1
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
    dataset_features_z["Bias"] = 1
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
        #print(max(result, key=result.get), " ", dataset.iloc[i, dataset.columns.get_loc('Hogwarts House')])
        i+=1

    print(yes/i)




result_test_set()
result_train_set()


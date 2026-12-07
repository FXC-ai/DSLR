import pandas as pd
import numpy as np
from DSLR.model import logreg_model

class logreg_predictor:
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
        result = pd.DataFrame(predictions, columns=["Hogwarts House"])
        result.to_csv("houses.csv", index_label="Index")
        return pd.DataFrame(predictions)
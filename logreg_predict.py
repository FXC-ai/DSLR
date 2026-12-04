import numpy as np
import pandas as pd
from model import logreg_model

class Logreg_predict:
    def __init__(self, x_dataset: np.ndarray, y_datasets: dict[str, np.ndarray], thetas : dict[str, np.ndarray], categories : list):
        self.x_dataset = np.hstack([x_dataset, np.ones((x_dataset.shape[0], 1))])
        self.y_dataset = y_datasets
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
        result = pd.Series(predictions);
        result.to_csv("result.csv")
        return pd.Series(predictions)



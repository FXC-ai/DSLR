import pandas as pd

class Transformer:

    def __init__(self, features : list[str]):
        self.features = features
        self.means = pd.Series()
        self.stds = pd.Series()

    def initialize(self, x_dataset):
        self.means = x_dataset[self.features].mean()
        self.stds = x_dataset[self.features].std()

    def load(self, means : pd.Series, stds : pd.Series):
        self.means = means
        self.stds = stds

    def z_score(self, dataset):
        standardized = ((dataset[self.features] - self.means[self.features]) / self.stds[self.features])
        return standardized.fillna(0)
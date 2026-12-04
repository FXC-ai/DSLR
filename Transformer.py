class Transformer:
    def __init__(self, x_dataset, features):
        self.features = features
        self.mean = x_dataset[features].mean()
        self.std = x_dataset[features].std()

    def z_score(self, dataset):
        standardized = ((dataset[self.features] - self.mean[self.features]) / self.std[self.features])
        return standardized.fillna(0)
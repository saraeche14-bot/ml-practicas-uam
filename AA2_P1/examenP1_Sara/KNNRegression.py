import numpy as np

class KNNRegression:
    def __init__(self, k=3, distance_metric=None):
        """
        Inicializa el clasificador KNN.
        Parámetros:
        - k: Número de vecinos a considerar.
        - distance_metric: Función de distancia que toma dos vectores y devuelve un escalar.
        """
        self.k = k
        if distance_metric is None:
            self.distance_metric = lambda a, b: np.linalg.norm(a - b)
        else:
            self.distance_metric = distance_metric
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        """
        Ajusta el modelo KNN a los datos de entrenamiento.
        Parámetros:
        - X: Matriz de características de entrenamiento.
        - y: Vector de etiquetas de entrenamiento.
        """
        self.X_train = X
        self.y_train = y


    def predict(self, X):
        X = np.array(X)
        predictions = []
        for x in X:
            distances = np.array([self.distance_metric(x, xi) for xi in self.X_train])
            neighbors_idx = np.argsort(distances)[:self.k]
            neighbor_labels = self.y_train[neighbors_idx]
            mean_atributos = np.mean(neighbor_labels) #EN lugar de la moda, la media, porque claro, es regresión. 
            predictions.append(mean_atributos)
        return np.array(predictions)

    
# --- Métodos necesarios para sklearn ---
    def get_params(self, deep=True):
        return {"k": self.k, "distance_metric": self.distance_metric}

    def set_params(self, **params):
        for param, value in params.items():
            setattr(self, param, value)
        return self
    



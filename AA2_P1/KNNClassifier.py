#!/usr/bin/env python3
# -*- coding: utf-8 -*- 
"""
Plantilla de práctica: KNN, optimización de hiperparámetros y selección de atributos (mRMR)

Instrucciones:
- Completa la implementación de la clase KNNClassifier.
- Asegúrate de que todos los tests en test_practica_1.py pasen correctamente. Para ello ejecuta `pytest` en la terminal.

Requisitos:
- Python 3.9+
- numpy, scipy (opcional), scikit-learn, pandas (opcional para reportes)

Autor: Sara Echeverribar y Raquel Vallejo
"""
from scipy.stats import mode
import numpy as np

class KNNClassifier:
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
            #esto lo hacemos así para que en el apartado 2e se pueda usar otra distancia
            distances = np.array([self.distance_metric(x, xi) for xi in self.X_train])

            neighbors_idx = np.argsort(distances)[:self.k]
            neighbor_labels = self.y_train[neighbors_idx]
            majority_label = mode(neighbor_labels, keepdims=True).mode[0]
            predictions.append(majority_label)
        return np.array(predictions)
    
# --- Métodos necesarios para sklearn ---
    def get_params(self, deep=True):
        return {"k": self.k, "distance_metric": self.distance_metric}

    def set_params(self, **params):
        for param, value in params.items():
            setattr(self, param, value)
        return self

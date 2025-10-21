"""
Planta de la práctica 1: mRMR (Minimum Redundancy Maximum Relevance)
Instrucciones:
- Completa la implementación de la clase mRMR.
- Asegúrate de que todos los tests en test_practica_1.py pasen correctamente. Para ello ejecuta `pytest` en la terminal.

Requisitos:
- Python 3.9+
- numpy, scipy (opcional), scikit-learn, pandas (opcional para reportes)

Autor: Sara Echeverribar y Raquel Vallejo
"""

from sklearn.feature_selection import mutual_info_regression
import numpy as np

class mRMR:
    def __init__(self, n_features: int):
        """
        Inicializa el selector mRMR.

        Parámetros:
        - n_features: Número de características a seleccionar.
        """
        self.n_features = n_features
        self.selected_features_ = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Ajusta el selector mRMR a los datos.

        Parámetros:
        - X: Matriz de características de entrada.
        - y: Vector de etiquetas objetivo.
        """
        n_features = X.shape[1]
        selected = []
        remaining = list(range(n_features))

        mi = mutual_info_regression(X, y, random_state=0)
        # Primer atributo: el de mayor MI con la clase
        first = (np.argmax(mi))
        selected.append(first)
        remaining.remove(first)

        # Iterativamente seleccionar el resto
        while len(selected) < self.n_features:
            scores = []

            for feat in remaining:
                rel = mi[feat]
                # Calcular redundancia solo contra los ya seleccionados
                redundancias = np.mean([
                    mutual_info_regression(X[:, [feat]], X[:, s], random_state=0)[0] for s in selected])
                score = rel - redundancias
                scores.append(score)

            best = remaining[np.argmax(scores)]
            selected.append(best)
            remaining.remove(best)

        self.selected_features_ = selected

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Disminuye la matriz de características a las características seleccionadas.     
        Parámetros:
        - X: Matriz de características de entrada.
        Retorna:
        - X_reduced: Matriz de características reducida.
        """
        if self.selected_features_ is None:
            raise RuntimeError("el modelo no está entrenado. Llama a fit primero.")
        return X[:, self.selected_features_]

    def fit_transform(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        self.fit(X, y)
        return self.transform(X)



import numpy as np

class PearsonmRMR:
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

        mi = np.array([np.corrcoef(X[:, i], y)[0,1] for i in remaining])

        first = (np.argmax(mi))
        selected.append(first)
        remaining.remove(first)

        # Iterativamente seleccionar el resto
        while len(selected) < self.n_features:
            scores = []

            for feat in remaining:
                rel = np.corrcoef(X[:, feat], y)[0, 1]
                # Calcular redundancia solo contra los ya seleccionados
                redundancias = np.mean([
                    np.corrcoef(X[:, feat], X[:, s])[0, 1] for s in selected
                ])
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



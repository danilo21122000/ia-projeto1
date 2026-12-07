"""SVC com verificação de convergência e pontuação das divisões de treino."""

from time import perf_counter
import warnings

from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from dados_experimento import avaliar_previsoes


class SVCVerificada(SVC):
    """Preserva o algoritmo SVC e recusa ajustes sem convergência em cada processo."""

    def fit(self, X, y, sample_weight=None):
        # O contexto precisa existir no processo que efetivamente executa fit.
        with threadpool_limits(limits=1), warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            super().fit(X, y, sample_weight=sample_weight)
        if self.fit_status_ != 0:
            raise ValueError("A SVM não terminou com status de convergência válido.")
        return self


def pontuar(modelo, X, y):
    """Uma previsão por conjunto, com métricas, contagens e tempo de avaliação."""
    inicio = perf_counter()
    with threadpool_limits(limits=1):
        medidas = avaliar_previsoes(y, modelo.predict(X))
    medidas["tempo_avaliacao_segundos"] = perf_counter() - inicio
    return medidas

"""Verifica ajuste da escala em cada dobra e recusa de falta de convergência."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import treinar_regressao_logistica as treinamento


class TestBuscaLogistica(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"x": [-3., -2., -1., 1., 2., 300.]})
        self.y = pd.Series([0, 0, 0, 1, 1, 1])
        self.cv = []
        for validacao in [np.array([0, 3]), np.array([1, 4]), np.array([2, 5])]:
            ajuste = np.setdiff1d(np.arange(6), validacao)
            self.cv.append((ajuste, validacao))
        self.treino = {"X": self.X, "y": self.y, "cv": self.cv}

    def test_escala_aprende_somente_o_ajuste_de_cada_dobra(self):
        original = self.X.copy(deep=True)
        pontuador_original = treinamento.pontuar
        medias_validadas = []

        def conferir_escala(modelo, X, y):
            # Na validação há duas linhas. A estatística esperada deve vir das
            # quatro linhas complementares, incluindo ou excluindo o extremo.
            if len(X) == 2:
                ajuste = self.X.drop(index=X.index)
                escala = modelo.named_steps["escala"]
                np.testing.assert_allclose(escala.mean_, ajuste.mean().to_numpy())
                np.testing.assert_allclose(escala.var_, ajuste.var(ddof=0).to_numpy())
                self.assertEqual(int(escala.n_samples_seen_), 4)
                medias_validadas.append(float(escala.mean_[0]))
            return pontuador_original(modelo, X, y)

        with patch.object(treinamento, "pontuar", side_effect=conferir_escala):
            busca, _ = treinamento.ajustar_busca("cedulas", self.treino, verbose=0)
        self.assertEqual(len(medias_validadas), 9)
        self.assertGreater(len(set(medias_validadas)), 1)
        np.testing.assert_allclose(busca.best_estimator_.named_steps["escala"].mean_, self.X.mean().to_numpy())
        self.assertEqual(int(busca.best_estimator_.named_steps["escala"].n_samples_seen_), 6)
        indice = int(busca.best_index_)
        media_manual = np.mean([busca.cv_results_[f"split{i}_test_f1_macro"][indice] for i in range(3)])
        self.assertAlmostEqual(busca.best_score_, media_manual)
        pd.testing.assert_frame_equal(self.X, original)

    def test_aviso_de_convergencia_interrompe_busca(self):
        def emitir_aviso(*args, **kwargs):
            warnings.warn("Ajuste fictício sem convergência", ConvergenceWarning)

        with patch.object(treinamento.LogisticRegression, "fit", side_effect=emitir_aviso):
            with self.assertRaises(ConvergenceWarning):
                treinamento.ajustar_busca("cedulas", self.treino, verbose=0)


if __name__ == "__main__":
    unittest.main()

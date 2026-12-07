"""Verifica isolamento da dobra, pesos de classes e recusa de não convergência."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import medir_custo_svm as piloto


class TestPilotoSVM(unittest.TestCase):
    def setUp(self):
        # O extremo 300 está apenas na validação; não deve influenciar a escala.
        self.treino = {
            "X": pd.DataFrame({"x": [-3., -2., -1., 1., 300., 2.]}),
            "y": pd.Series([0, 0, 0, 1, 0, 1]),
            "cv": [(np.array([0, 1, 2, 3]), np.array([4, 5]))],
            "indices_originais": np.array([11, 12, 15, 20, 22, 30]),
            "perfis": np.arange(100, 106),
        }

    def test_escala_pesos_e_indices_usam_somente_as_linhas_previstas(self):
        original = self.treino["X"].copy(deep=True)
        for kernel in ["linear", "rbf"]:
            with self.subTest(kernel=kernel), redirect_stdout(io.StringIO()):
                modelo, medidas, previsoes, _ = piloto.ajustar_piloto("cdc", self.treino, kernel)
                escala, classificador = modelo.named_steps["escala"], modelo.named_steps["classificador"]
                ajuste = self.treino["X"].iloc[:4]
                self.assertEqual(int(escala.n_samples_seen_), 4)
                np.testing.assert_allclose(escala.mean_, ajuste.mean().to_numpy())
                np.testing.assert_allclose(escala.var_, ajuste.var(ddof=0).to_numpy())
                np.testing.assert_allclose(classificador.class_weight_, [2 / 3, 2])
                val = previsoes.loc[previsoes["avaliacao"].eq("validacao_1")]
                np.testing.assert_array_equal(val["indice_linha"], [22, 30])
                np.testing.assert_array_equal(val["classe_real"], [0, 1])
                self.assertEqual(medidas["n_avaliacao"].tolist(), [4, 2])
                self.assertEqual(int(medidas.iloc[1][["vn", "fp", "fn", "vp"]].sum()), 2)
                pd.testing.assert_frame_equal(self.treino["X"], original)

    def test_aviso_de_convergencia_interrompe_o_piloto(self):
        def emitir_aviso(*args, **kwargs):
            warnings.warn("Ajuste fictício sem convergência", ConvergenceWarning)

        with patch.object(piloto.SVC, "fit", side_effect=emitir_aviso):
            with self.assertRaises(ConvergenceWarning):
                piloto.ajustar_piloto("cedulas", self.treino, "linear")


if __name__ == "__main__":
    unittest.main()

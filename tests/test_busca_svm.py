"""Verifica isolamento das dobras, convergência paralela e retomada da busca."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import joblib
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.datasets import make_circles
from sklearn.exceptions import ConvergenceWarning

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import treinar_svm as treinamento
from svm_experimento import SVCVerificada


def ajustar_sem_convergir():
    X, y = make_circles(n_samples=40, noise=0.1, random_state=42)
    return SVCVerificada(kernel="rbf", C=1, max_iter=1).fit(X, y)


class TestBuscaSVM(unittest.TestCase):
    def setUp(self):
        X = pd.DataFrame({"x": [-3., -2., -1., 1., 2., 300.]})
        y = pd.Series([0, 0, 0, 1, 1, 1])
        cv = []
        for val in [np.array([0, 3]), np.array([1, 4]), np.array([2, 5])]:
            cv.append((np.setdiff1d(np.arange(6), val), val))
        self.treino = {"X": X, "y": y, "cv": cv,
                       "indices_originais": np.array([10, 15, 20, 25, 30, 35]),
                       "perfis": np.arange(100, 106)}
        self.referencia = pd.DataFrame({"base": ["cdc", "cedulas"], "f1_macro": [0.4, 0.3]}).set_index("base")

    def executar_sintetico(self, saida, kernel="linear"):
        with patch.object(treinamento, "carregar_treinos", return_value=({"cedulas": self.treino}, {"dados_sha256": {"cedulas": "sintetico"}, "divisoes_sha256": {"divisao": "sintetica"}})):
            with patch.object(treinamento, "carregar_referencia", return_value=(self.referencia, "referencia_sintetica")):
                with redirect_stdout(io.StringIO()):
                    treinamento.executar("cedulas", kernel, 2, saida, verbose=0)

    def test_escala_e_escore_sao_da_dobra_e_nao_do_treino_completo(self):
        original = self.treino["X"].copy(deep=True)
        pontuar_original = treinamento.pontuar
        medias = []

        def conferir_escala(modelo, X, y):
            if len(X) == 2:
                ajuste = original.drop(index=X.index)
                escala = modelo.named_steps["escala"]
                np.testing.assert_allclose(escala.mean_, ajuste.mean().to_numpy())
                np.testing.assert_allclose(escala.var_, ajuste.var(ddof=0).to_numpy())
                self.assertEqual(int(escala.n_samples_seen_), 4)
                medias.append(float(escala.mean_[0]))
            return pontuar_original(modelo, X, y)

        with patch.object(treinamento, "pontuar", side_effect=conferir_escala):
            resultados, _ = treinamento.ajustar_busca("cedulas", "linear", self.treino, 1, verbose=0)
        self.assertEqual(len(medias), 6)
        self.assertGreater(len(set(medias)), 1)
        indice = treinamento.escolher_indice(resultados)
        media = np.mean([resultados[f"split{i}_test_f1_macro"][indice] for i in range(3)])
        self.assertAlmostEqual(media, resultados["mean_test_f1_macro"][indice])
        pd.testing.assert_frame_equal(original, self.treino["X"])

    def test_falta_de_convergencia_e_recusada_no_processo_filho(self):
        with self.assertRaises(ConvergenceWarning):
            Parallel(n_jobs=2, backend="loky")([delayed(ajustar_sem_convergir)()])

    def test_resultado_concluido_e_reutilizado_e_arquivo_alterado_e_recusado(self):
        with tempfile.TemporaryDirectory(prefix="ia-teste-busca-svm-") as pasta:
            saida = Path(pasta)
            self.executar_sintetico(saida)
            modelo = joblib.load(saida / "modelo.joblib")
            self.assertEqual(int(modelo.named_steps["escala"].n_samples_seen_), 6)
            np.testing.assert_allclose(modelo.named_steps["escala"].mean_, self.treino["X"].mean().to_numpy())
            pred = pd.read_csv(saida / "previsoes_treino.csv")
            np.testing.assert_array_equal(pred["indice_linha"], self.treino["indices_originais"])
            np.testing.assert_array_equal(pred["classe_prevista"], modelo.predict(self.treino["X"]))
            antes = {p.name: p.read_bytes() for p in saida.iterdir()}
            with patch.object(treinamento, "ajustar_busca", side_effect=AssertionError("Não repetir a busca")):
                with patch.object(SVCVerificada, "fit", side_effect=AssertionError("Não repetir fit")):
                    self.executar_sintetico(saida)
            self.assertEqual(antes, {p.name: p.read_bytes() for p in saida.iterdir()})
            with (saida / "previsoes_treino.csv").open("a") as arquivo:
                arquivo.write("\n")
            with self.assertRaises(ValueError):
                self.executar_sintetico(saida)

    def test_interrupcao_apos_salvar_modelo_reaproveita_busca_e_reajuste(self):
        with tempfile.TemporaryDirectory(prefix="ia-teste-retomada-svm-") as pasta:
            saida = Path(pasta)
            with patch.object(treinamento, "salvar_finais", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    self.executar_sintetico(saida, kernel="rbf")
            self.assertTrue((saida / "metadados_busca.json").is_file())
            self.assertTrue((saida / "metadados_modelo.json").is_file())
            self.assertFalse((saida / "metadados.json").exists())
            with patch.object(treinamento, "ajustar_busca", side_effect=AssertionError("Não repetir a busca")):
                with patch.object(SVCVerificada, "fit", side_effect=AssertionError("Não repetir fit")):
                    self.executar_sintetico(saida, kernel="rbf")
            self.assertTrue((saida / "metadados.json").is_file())


if __name__ == "__main__":
    unittest.main()

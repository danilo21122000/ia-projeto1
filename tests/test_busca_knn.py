"""Verifica escala por dobra, consultas em lotes, preservação e retomada de KNN."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import treinar_knn as treinamento


class TestBuscaKNN(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        X = pd.DataFrame(rng.normal(size=(66, 3)), columns=["x1", "x2", "x3"])
        X.loc[65, "x1"] = 300.
        y = pd.Series(np.tile([0, 0, 0, 1, 1, 1], 11))
        cv = []
        for rodada in range(3):
            val = np.flatnonzero(np.arange(66) % 3 == rodada)
            cv.append((np.setdiff1d(np.arange(66), val), val))
        self.treino = {"X": X, "y": y, "cv": cv,
                       "indices_originais": np.arange(66)*3+10,
                       "perfis": np.arange(100, 166)}
        self.referencia = pd.DataFrame({"base": ["cdc", "cedulas"], "f1_macro": [0.4, 0.3]}).set_index("base")

    def executar_sintetico(self, saida):
        with patch.object(treinamento, "carregar_treinos", return_value=({"cedulas": self.treino}, {"dados_sha256": {"cedulas": "sintetico"}, "divisoes_sha256": {"divisao": "sintetica"}})):
            with patch.object(treinamento, "carregar_referencia", return_value=(self.referencia, "referencia_sintetica")):
                with redirect_stdout(io.StringIO()):
                    treinamento.executar("cedulas", 2, saida, verbose=0)

    def test_escala_aprende_apenas_o_ajuste_de_cada_dobra(self):
        original = self.treino["X"].copy(deep=True)
        pontuar_original = treinamento.pontuar
        medias = []

        def conferir_escala(modelo, X, y):
            if len(X) == 22:
                ajuste = original.drop(index=X.index)
                escala = modelo.named_steps["escala"]
                np.testing.assert_allclose(escala.mean_, ajuste.mean().to_numpy())
                np.testing.assert_allclose(escala.var_, ajuste.var(ddof=0).to_numpy())
                self.assertEqual(int(escala.n_samples_seen_), 44)
                self.assertEqual(modelo.named_steps["classificador"].n_samples_fit_, 44)
                medias.append(float(escala.mean_[0]))
            return pontuar_original(modelo, X, y)

        with patch.object(treinamento, "pontuar", side_effect=conferir_escala):
            resultados, _ = treinamento.ajustar_busca(self.treino, 1, verbose=0)
        self.assertEqual(len(medias), 9)
        self.assertGreater(len(set(medias)), 1)
        indice = treinamento.escolher_indice(resultados)
        self.assertAlmostEqual(resultados["mean_test_f1_macro"][indice], np.mean([
            resultados[f"split{i}_test_f1_macro"][indice] for i in range(3)]))
        pd.testing.assert_frame_equal(original, self.treino["X"])

    def test_lotes_preservam_predicoes_e_incluem_o_proprio_ponto_no_treino(self):
        modelo = treinamento.criar_pipeline().set_params(classificador__n_neighbors=5)
        modelo.fit(self.treino["X"], self.treino["y"])
        novas = pd.DataFrame(np.random.default_rng(7).normal(size=(13, 3)), columns=self.treino["X"].columns)
        with threadpool_limits(limits=1):
            for consultas in [novas, self.treino["X"]]:
                diretas = modelo.predict(consultas)
                for tamanho in [1, 7, 512]:
                    np.testing.assert_array_equal(treinamento.prever_em_lotes(modelo, consultas, tamanho), diretas)
        proprio = treinamento.criar_pipeline().set_params(classificador__n_neighbors=1)
        proprio.fit(self.treino["X"], self.treino["y"])
        np.testing.assert_array_equal(treinamento.prever_em_lotes(proprio, self.treino["X"], 7), self.treino["y"])

    def test_execucao_paralela_reutiliza_etapas_e_recusa_alteracoes(self):
        with tempfile.TemporaryDirectory(prefix="ia-teste-busca-knn-") as pasta:
            saida = Path(pasta)
            self.executar_sintetico(saida)
            modelo = joblib.load(saida / "modelo.joblib")
            self.assertEqual(modelo.named_steps["classificador"].n_samples_fit_, 66)
            np.testing.assert_allclose(modelo.named_steps["escala"].mean_, self.treino["X"].mean())
            previsoes = pd.read_csv(saida / "previsoes_treino.csv")
            np.testing.assert_array_equal(previsoes["indice_linha"], self.treino["indices_originais"])
            np.testing.assert_array_equal(previsoes["perfil"], self.treino["perfis"])
            np.testing.assert_array_equal(previsoes["classe_prevista"], treinamento.prever_em_lotes(modelo, self.treino["X"]))
            antes = {p.name: p.read_bytes() for p in saida.iterdir()}
            with patch.object(treinamento, "ajustar_busca", side_effect=AssertionError("Não repetir busca")):
                with patch.object(KNeighborsClassifier, "fit", side_effect=AssertionError("Não repetir fit")):
                    with patch.object(treinamento, "prever_em_lotes", side_effect=AssertionError("Não repetir previsões")):
                        self.executar_sintetico(saida)
            self.assertEqual(antes, {p.name: p.read_bytes() for p in saida.iterdir()})
            with (saida / "previsoes_treino.csv").open("a") as arquivo:
                arquivo.write("\n")
            with self.assertRaises(ValueError):
                self.executar_sintetico(saida)

    def test_retomada_apos_modelo_salvo_nao_repete_busca_ou_fit(self):
        with tempfile.TemporaryDirectory(prefix="ia-teste-retomada-knn-") as pasta:
            saida = Path(pasta)
            with patch.object(treinamento, "salvar_finais", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    self.executar_sintetico(saida)
            self.assertTrue((saida / "metadados_modelo.json").is_file())
            self.assertFalse((saida / "metadados.json").exists())
            with patch.object(treinamento, "ajustar_busca", side_effect=AssertionError("Não repetir busca")):
                with patch.object(KNeighborsClassifier, "fit", side_effect=AssertionError("Não repetir fit")):
                    self.executar_sintetico(saida)
            self.assertTrue((saida / "metadados.json").is_file())


if __name__ == "__main__":
    unittest.main()

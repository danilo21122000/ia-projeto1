"""Verifica consultas completas, projeção de todos os pontos e modelos fixos."""

from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import visualizar_fronteiras_cedulas as figuras
from svm_experimento import SVCVerificada


class TestFatia(unittest.TestCase):
    def test_grade_completa_com_valores_definidos_somente_pelo_treino(self):
        X = pd.DataFrame({"variance": [-2., -1., 0., 1., 2.],
            "skewness": [-3., -1., 1., 3., 5.], "curtosis": [10., 20., 30., 40., 50.],
            "entropy": [-5., -4., -3., -2., -1.]})
        grade, parametros = figuras.montar_fatia(X, pontos_por_eixo=3)
        self.assertEqual(grade.columns.tolist(), figuras.ENTRADAS)
        self.assertEqual(len(grade), 9)
        np.testing.assert_allclose(grade.iloc[[0, 4, 8]],
            [[-2.2, -3.4, 30., -3.], [0., 1., 30., -3.], [2.2, 5.4, 30., -3.]], atol=1e-12)
        self.assertEqual(parametros["fixos"], {"curtosis": 30., "entropy": -3.})
        with self.assertRaises(ValueError):
            figuras.montar_fatia(X[figuras.ENTRADAS[::-1]])


class TestFronteirasPreservadas(unittest.TestCase):
    def setUp(self):
        self.temporaria = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporaria.cleanup)
        self.raiz = Path(self.temporaria.name)
        x = np.linspace(-3., 3., 44)
        X = pd.DataFrame({"variance": x, "skewness": np.sin(x),
            "curtosis": np.cos(x), "entropy": x / 4 + np.sin(2 * x)})
        y = pd.Series((x > 0).astype(int))
        i_teste = np.array([4, 16, 28, 40])
        i_treino = np.setdiff1d(np.arange(44), i_teste)
        self.treino, self.teste = [{"X": X.iloc[i].reset_index(drop=True),
            "y": y.iloc[i].reset_index(drop=True), "indices_originais": i,
            "perfis": i + 100} for i in [i_treino, i_teste]]
        self.grade, fatia = figuras.montar_fatia(self.treino["X"], pontos_por_eixo=3)
        self.pontos = figuras.reunir_pontos(self.treino, self.teste, fatia)
        estimadores = {"regressao_logistica": LogisticRegression(C=10, l1_ratio=0., max_iter=2000),
            "svm_linear": SVCVerificada(kernel="linear", C=1),
            "svm_rbf": SVCVerificada(kernel="rbf", C=1),
            "knn": KNeighborsClassifier(n_neighbors=5, weights="uniform", metric="euclidean", algorithm="brute", n_jobs=1)}
        (self.raiz / "modelos").mkdir()
        registros = []
        self.esperadas = {}
        self.pontuacoes_esperadas = {}
        with threadpool_limits(limits=1):
            for metodo in figuras.METODOS:
                modelo = Pipeline([("escala", StandardScaler()), ("classificador", estimadores[metodo])]).fit(self.treino["X"], self.treino["y"])
                self.esperadas[metodo] = modelo.predict(self.grade)
                if metodo != "knn":
                    self.pontuacoes_esperadas[metodo] = modelo.decision_function(self.grade)
                caminho = self.raiz / "modelos" / f"{metodo}.joblib"
                joblib.dump(modelo, caminho)
                simples = {"n_neighbors": 5} if metodo == "knn" else {"C": estimadores[metodo].C}
                if metodo == "svm_rbf":
                    simples["gamma"] = "scale"
                registros.append({"metodo": metodo, "modelo": str(caminho.relative_to(self.raiz)),
                    "modelo_sha256": figuras.assinatura(caminho), "parametros": json.dumps(simples),
                    "parametros_classificador": estimadores[metodo].get_params(deep=False)})
        self.contexto = {"formato": 1, "base": "cedulas", "parametros_fatia": fatia,
            "n_treino": 40, "n_teste": 4, "n_pontos": 44, "modelos": registros}
        self.saida = self.raiz / "figuras"

    def executar(self):
        dados = deepcopy((self.contexto, self.treino, self.pontos, self.grade))
        with patch.object(figuras, "PROJETO", self.raiz), patch.object(figuras, "preparar_visualizacao", return_value=dados), redirect_stdout(io.StringIO()):
            figuras.executar(self.saida)

    def test_modelos_fixos_previsoes_com_quatro_entradas_e_reutilizacao(self):
        with ExitStack() as bloqueios:
            for nome in ["sklearn.pipeline.Pipeline.fit", "sklearn.preprocessing.StandardScaler.fit",
                "sklearn.linear_model.LogisticRegression.fit", "sklearn.svm.SVC.fit", "sklearn.neighbors.KNeighborsClassifier.fit"]:
                bloqueios.enter_context(patch(nome, side_effect=AssertionError("Nenhum novo fit permitido")))
            self.executar()
        salvo = figuras.ler_csv(self.saida / "grade_e_previsoes.csv")
        np.testing.assert_allclose(salvo[figuras.ENTRADAS], self.grade, rtol=0, atol=1e-12)
        for registro in self.contexto["modelos"]:
            metodo = registro["metodo"]
            np.testing.assert_array_equal(salvo[f"previsao_{metodo}"], self.esperadas[metodo])
            if metodo != "knn":
                np.testing.assert_allclose(salvo[f"pontuacao_{metodo}"], self.pontuacoes_esperadas[metodo], rtol=0, atol=1e-12)
            self.assertEqual(figuras.assinatura(self.raiz / registro["modelo"]), registro["modelo_sha256"])
        pontos = figuras.ler_csv(self.saida / "pontos_projetados.csv")
        pd.testing.assert_frame_equal(pontos, self.pontos, check_dtype=False)
        meta = figuras.ler_json(self.saida / "metadados.json")
        self.assertFalse(meta["novos_ajustes"])
        self.assertFalse(meta["novas_metricas_de_teste"])
        figuras.conferir_hashes(self.saida, meta["artefatos_sha256"])
        antes = {p.name: p.read_bytes() for p in self.saida.iterdir()}
        with patch.object(figuras.joblib, "load", side_effect=AssertionError("Sem recarregar modelos")), patch.object(figuras, "prever_grade", side_effect=AssertionError("Sem repetir consultas")):
            self.executar()
        self.assertEqual(antes, {p.name: p.read_bytes() for p in self.saida.iterdir()})
        adulterado = self.saida / "grade_e_previsoes.csv"
        adulterado.write_text(adulterado.read_text() + "linha alterada\n")
        bytes_alterados = adulterado.read_bytes()
        with patch.object(figuras.joblib, "load", side_effect=AssertionError("Sem chegar aos modelos")), self.assertRaises(ValueError):
            self.executar()
        self.assertEqual(bytes_alterados, adulterado.read_bytes())

    def test_projecao_preserva_todos_os_indices_e_recusa_pontos_fora_do_quadro(self):
        np.testing.assert_array_equal(self.pontos["indice_linha"], np.arange(44))
        self.assertEqual(self.pontos["conjunto"].value_counts().to_dict(), {"treino": 40, "teste": 4})
        teste = deepcopy(self.teste)
        teste["X"].loc[0, "variance"] = 1000
        with self.assertRaises(ValueError):
            figuras.reunir_pontos(self.treino, teste, self.contexto["parametros_fatia"])


if __name__ == "__main__":
    unittest.main()

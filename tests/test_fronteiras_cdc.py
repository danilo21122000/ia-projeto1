"""Verifica códigos válidos, contagens completas e consultas CDC sem novos ajustes."""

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
import visualizar_fronteiras_cdc as figuras
from svm_experimento import SVCVerificada


def entradas_ficticias(n):
    fixos = dict.fromkeys(figuras.ENTRADAS, 0.)
    fixos.update(CholCheck=1., PhysActivity=1., Fruits=1., Veggies=1.,
        AnyHealthcare=1., GenHlth=2., Age=8., Education=5., Income=7., BMI=22.)
    return pd.DataFrame({nome: np.full(n, fixos[nome]) for nome in figuras.ENTRADAS})


class TestFatiaCDC(unittest.TestCase):
    def test_grade_inteira_com_21_entradas_e_recusa_de_mediana_categorica_fracionaria(self):
        X = entradas_ficticias(5)
        X["BMI"] = [20., 21., 22., 23., 24.]
        X["PhysHlth"] = [0., 1., 2., 1., 0.]
        X["Age"] = [7., 8., 9., 10., 11.]
        grade, fatia = figuras.montar_fatia(X)
        self.assertEqual(grade.shape, (15, 21))
        self.assertEqual(fatia["dimensoes_grade"], [3, 5])
        self.assertEqual(len(fatia["fixos"]), 19)
        np.testing.assert_array_equal(grade[["BMI", "PhysHlth"]].iloc[[0, 7, 14]], [[20, 0], [22, 1], [24, 2]])
        np.testing.assert_array_equal(grade["Age"], np.full(15, 9.))
        self.assertTrue(np.equal(grade, np.floor(grade)).all().all())
        invalidas = X.iloc[:2].copy()
        invalidas["HighBP"] = [0., 1.]
        with self.assertRaises(ValueError):
            figuras.montar_fatia(invalidas)
        invalidas = X.copy()
        invalidas.loc[0, "PhysHlth"] = .5
        with self.assertRaises(ValueError):
            figuras.montar_fatia(invalidas)

    def test_contagens_preservam_repeticoes_rotulos_e_conjuntos(self):
        X = entradas_ficticias(6)
        X["BMI"] = [20., 20., 21., 20., 21., 20.]
        X["PhysHlth"] = [0., 0., 1., 0., 1., 0.]
        y = pd.Series([0, 1, 0, 1, 1, 0])
        dados = [{"X": X.iloc[i].reset_index(drop=True), "y": y.iloc[i].reset_index(drop=True),
            "indices_originais": i, "perfis": i + 100} for i in [np.arange(3), np.arange(3, 6)]]
        _, fatia = figuras.montar_fatia(dados[0]["X"])
        pontos, contagens = figuras.reunir_projecoes(*dados, fatia)
        np.testing.assert_array_equal(pontos["indice_linha"], np.arange(6))
        np.testing.assert_array_equal(contagens[["BMI", "PhysHlth", "n_observacoes", "n_treino", "n_teste", "n_classe_0", "n_classe_1"]],
            [[20, 0, 4, 2, 2, 2, 2], [21, 1, 2, 1, 1, 1, 1]])
        self.assertEqual(int(contagens["n_observacoes"].sum()), 6)
        dados[1]["X"].loc[0, "BMI"] = 50
        with self.assertRaises(ValueError):
            figuras.reunir_projecoes(*dados, fatia)


class TestModelosFixosCDC(unittest.TestCase):
    def test_execucao_completa_reutilizacao_e_preservacao(self):
        with tempfile.TemporaryDirectory() as temporaria:
            raiz = Path(temporaria)
            X = entradas_ficticias(61)
            X["BMI"] = 20 + np.arange(61) % 7
            X["PhysHlth"] = np.arange(61) % 4
            X["HighBP"] = (np.arange(61) % 3 == 0).astype(float)
            y = pd.Series((X["BMI"] >= 23).astype(int))
            i_teste = np.arange(3, 60, 6)
            i_treino = np.setdiff1d(np.arange(61), i_teste)
            treino, teste = [{"X": X.iloc[i].reset_index(drop=True), "y": y.iloc[i].reset_index(drop=True),
                "indices_originais": i, "perfis": i + 100} for i in [i_treino, i_teste]]
            grade, fatia = figuras.montar_fatia(treino["X"])
            pontos, contagens = figuras.reunir_projecoes(treino, teste, fatia)
            estimadores = {"regressao_logistica": LogisticRegression(C=10, class_weight="balanced", l1_ratio=0., max_iter=2000),
                "svm_linear": SVCVerificada(kernel="linear", C=1, class_weight="balanced"),
                "svm_rbf": SVCVerificada(kernel="rbf", C=1, gamma=.1, class_weight="balanced"),
                "knn": KNeighborsClassifier(n_neighbors=5, weights="uniform", metric="euclidean", algorithm="brute", n_jobs=1)}
            (raiz / "modelos").mkdir()
            registros, esperadas, pontuacoes = [], {}, {}
            with threadpool_limits(limits=1):
                for metodo in figuras.METODOS:
                    modelo = Pipeline([("escala", StandardScaler()), ("classificador", estimadores[metodo])]).fit(treino["X"], treino["y"])
                    esperadas[metodo] = modelo.predict(grade)
                    if metodo != "knn":
                        pontuacoes[metodo] = modelo.decision_function(grade)
                    caminho = raiz / "modelos" / f"{metodo}.joblib"
                    joblib.dump(modelo, caminho)
                    simples = {"n_neighbors": 5} if metodo == "knn" else {"C": estimadores[metodo].C}
                    if metodo == "svm_rbf":
                        simples["gamma"] = .1
                    registros.append({"metodo": metodo, "modelo": str(caminho.relative_to(raiz)),
                        "modelo_sha256": figuras.assinatura(caminho), "parametros": json.dumps(simples),
                        "parametros_classificador": estimadores[metodo].get_params(deep=False)})
            contexto = {"base": "cdc", "parametros_fatia": fatia, "n_treino": len(i_treino),
                "n_teste": len(i_teste), "n_observacoes": 61, "modelos": registros}
            saida = raiz / "figuras"
            def executar():
                dados = deepcopy((contexto, treino, pontos, contagens, grade))
                with patch.object(figuras, "PROJETO", raiz), patch.object(figuras, "preparar_visualizacao", return_value=dados), redirect_stdout(io.StringIO()):
                    figuras.executar(saida)
            with ExitStack() as bloqueios:
                for nome in ["sklearn.pipeline.Pipeline.fit", "sklearn.preprocessing.StandardScaler.fit", "sklearn.linear_model.LogisticRegression.fit", "sklearn.svm.SVC.fit", "sklearn.neighbors.KNeighborsClassifier.fit"]:
                    bloqueios.enter_context(patch(nome, side_effect=AssertionError("Sem novos fits")))
                executar()
            salvo = figuras.ler_csv(saida / "grade_e_previsoes.csv")
            np.testing.assert_allclose(salvo[figuras.ENTRADAS], grade, rtol=0, atol=1e-12)
            for registro in registros:
                metodo = registro["metodo"]
                np.testing.assert_array_equal(salvo[f"previsao_{metodo}"], esperadas[metodo])
                if metodo != "knn":
                    np.testing.assert_allclose(salvo[f"pontuacao_{metodo}"], pontuacoes[metodo], rtol=0, atol=1e-12)
                self.assertEqual(figuras.assinatura(raiz / registro["modelo"]), registro["modelo_sha256"])
            pd.testing.assert_frame_equal(figuras.ler_csv(saida / "pontos_projetados.csv"), pontos, check_dtype=False)
            pd.testing.assert_frame_equal(figuras.ler_csv(saida / "contagens_projecoes.csv"), contagens, check_dtype=False)
            self.assertEqual(len(figuras.ler_csv(saida / "valores_fixos.csv")), 19)
            meta = figuras.ler_json(saida / "metadados.json")
            figuras.conferir_hashes(saida, meta["artefatos_sha256"])
            self.assertFalse(meta["novos_ajustes"])
            self.assertFalse(meta["novas_metricas_de_teste"])
            antes = {p.name: p.read_bytes() for p in saida.iterdir()}
            with patch.object(figuras.joblib, "load", side_effect=AssertionError("Sem carregar modelos")), patch.object(figuras, "prever_grade", side_effect=AssertionError("Sem repetir consultas")):
                executar()
            self.assertEqual(antes, {p.name: p.read_bytes() for p in saida.iterdir()})
            adulterado = saida / "contagens_projecoes.csv"
            adulterado.write_text(adulterado.read_text() + "alterado\n")
            bytes_alterados = adulterado.read_bytes()
            with patch.object(figuras.joblib, "load", side_effect=AssertionError("Sem chegar aos modelos")), self.assertRaises(ValueError):
                executar()
            self.assertEqual(bytes_alterados, adulterado.read_bytes())


if __name__ == "__main__":
    unittest.main()

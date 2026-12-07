"""Confere avaliação de modelos fixos, índices de teste, preservação e retomada."""

from contextlib import ExitStack, redirect_stdout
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
import avaliar_teste as avaliacao
from dados_experimento import avaliar_previsoes, separar_treino
from preparar_divisoes import assinatura
from svm_experimento import SVCVerificada


class TestAvaliacaoTeste(unittest.TestCase):
    def setUp(self):
        self.temporaria = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporaria.cleanup)
        self.raiz = Path(self.temporaria.name)
        x = np.r_[np.linspace(-3., -0.1, 15), np.linspace(0.1, 3., 15)]
        X = pd.DataFrame({"x1": x, "x2": np.sin(x)})
        y = pd.Series([0] * 15 + [1] * 15)
        self.treino = {"X": X, "y": y, "indices_originais": np.arange(30) * 2, "perfis": np.arange(30)}
        tx = np.array([-4., -0.4, -0.05, 0.05, 0.4, 4.])
        self.teste = {"X": pd.DataFrame({"x1": tx, "x2": np.sin(tx)}),
                      "y": pd.Series([0, 0, 1, 0, 1, 1]),
                      "indices_originais": np.array([61, 65, 71, 72, 80, 83]), "perfis": np.arange(100, 106)}
        classificadores = {
            "svm_rbf": SVCVerificada(kernel="rbf", C=1),
            "knn": KNeighborsClassifier(n_neighbors=5, weights="uniform", metric="euclidean", algorithm="brute", n_jobs=1),
            "regressao_logistica": LogisticRegression(C=10, l1_ratio=0., max_iter=2000),
            "svm_linear": SVCVerificada(kernel="linear", C=1),
        }
        self.esperadas, registros = {}, []
        (self.raiz / "modelos").mkdir()
        with threadpool_limits(limits=1):
            for i, (metodo, classificador) in enumerate(classificadores.items()):
                modelo = Pipeline([("escala", StandardScaler()), ("classificador", classificador)]).fit(X, y)
                caminho = self.raiz / "modelos" / f"{metodo}.joblib"
                joblib.dump(modelo, caminho)
                self.esperadas[metodo] = modelo.predict(self.teste["X"])
                medidas = avaliar_previsoes(y, modelo.predict(X))
                simples = {"n_neighbors": 5} if metodo == "knn" else {"C": classificador.C}
                if metodo == "svm_rbf":
                    simples["gamma"] = "scale"
                registros.append({"base": "cedulas", "metodo": metodo,
                    "modelo": str(caminho.relative_to(self.raiz)), "modelo_sha256": assinatura(caminho),
                    "parametros": json.dumps(simples), "parametros_classificador": classificador.get_params(deep=False),
                    "f1_macro_treino_completo": medidas["f1_macro"], "acuracia_treino_completo": medidas["acuracia"],
                    "media_validacao_f1_macro": .95 - .05 * i, "media_validacao_acuracia": .95 - .05 * i})
        self.esperadas["referencia"] = np.zeros(len(self.teste["y"]), dtype=int)
        ref = avaliar_previsoes(y, np.zeros(len(y), dtype=int))
        self.contexto = {"formato": 1, "base": "cedulas", "n_treino": len(y), "n_teste": len(tx),
            "perfis_teste": len(tx), "modelos": registros,
            "referencia": {"classe_prevista": 0, "parametros": '{"strategy": "most_frequent"}',
                "f1_macro_treino_completo": ref["f1_macro"], "acuracia_treino_completo": ref["acuracia"],
                "media_validacao_f1_macro": ref["f1_macro"], "media_validacao_acuracia": ref["acuracia"]},
            "comparacao": {"metodo_a": "svm_rbf", "metodo_b": "knn"},
            "bootstrap_posterior": avaliacao.BOOTSTRAP_POSTERIOR}
        self.saida = self.raiz / "resultados"

    def executar(self):
        with patch.object(avaliacao, "PROJETO", self.raiz), patch.object(avaliacao, "preparar_avaliacao", return_value=(self.contexto, self.treino, self.teste)), redirect_stdout(io.StringIO()):
            avaliacao.executar("cedulas", self.saida)

    def test_modelos_fixos_protocolo_antes_das_previsoes_e_reutilizacao(self):
        hashes = {r["modelo"]: assinatura(self.raiz / r["modelo"]) for r in self.contexto["modelos"]}
        prever = avaliacao.prever_teste
        chamadas = []
        def conferir_protocolo(modelo, X):
            protocolo = json.loads((self.saida / "protocolo_avaliacao.json").read_text())
            self.assertEqual(protocolo["bootstrap_posterior"], avaliacao.BOOTSTRAP_POSTERIOR)
            self.assertEqual(protocolo["comparacao"], self.contexto["comparacao"])
            self.assertEqual(int(modelo.named_steps["escala"].n_samples_seen_), 30)
            chamadas.append(len(X))
            return prever(modelo, X)
        with ExitStack() as bloqueios:
            for nome in ["sklearn.pipeline.Pipeline.fit", "sklearn.preprocessing.StandardScaler.fit", "sklearn.linear_model.LogisticRegression.fit", "sklearn.svm.SVC.fit", "sklearn.neighbors.KNeighborsClassifier.fit"]:
                bloqueios.enter_context(patch(nome, side_effect=AssertionError("Nenhum novo fit permitido")))
            bloqueios.enter_context(patch.object(avaliacao, "prever_teste", side_effect=conferir_protocolo))
            self.executar()
        self.assertEqual(chamadas, [6] * 4)
        for metodo, esperado in self.esperadas.items():
            pred = pd.read_csv(self.saida / f"previsoes_{metodo}.csv")
            np.testing.assert_array_equal(pred["classe_prevista"], esperado)
            np.testing.assert_array_equal(pred["indice_linha"], self.teste["indices_originais"])
            np.testing.assert_array_equal(pred["perfil"], self.teste["perfis"])
            medidas = avaliar_previsoes(self.teste["y"], esperado)
            meta = json.loads((self.saida / f"metadados_{metodo}.json").read_text())
            self.assertEqual(meta["medidas"], medidas)
        for nome, sha in hashes.items():
            self.assertEqual(assinatura(self.raiz / nome), sha)
        antes = {p.name: p.read_bytes() for p in self.saida.iterdir()}
        with patch.object(avaliacao.joblib, "load", side_effect=AssertionError("Não recarregar modelos")), patch.object(avaliacao, "prever_teste", side_effect=AssertionError("Não repetir previsões")):
            self.executar()
        self.assertEqual(antes, {p.name: p.read_bytes() for p in self.saida.iterdir()})

    def test_retomada_preserva_metodos_concluidos(self):
        prever = avaliacao.prever_teste
        chamadas = []
        def interromper(modelo, X):
            chamadas.append(1)
            if len(chamadas) == 2:
                raise KeyboardInterrupt()
            return prever(modelo, X)
        with patch.object(avaliacao, "prever_teste", side_effect=interromper), self.assertRaises(KeyboardInterrupt):
            self.executar()
        primeiro = self.saida / "previsoes_svm_rbf.csv"
        sha = assinatura(primeiro)
        with patch.object(avaliacao, "prever_teste", wraps=prever) as chamadas_restantes:
            self.executar()
        self.assertEqual(chamadas_restantes.call_count, 3)
        self.assertEqual(assinatura(primeiro), sha)

    def test_previsoes_alteradas_sao_recusadas(self):
        self.executar()
        caminho = self.saida / "previsoes_referencia.csv"
        caminho.write_text(caminho.read_text() + "999,999,1,1\n", encoding="utf-8")
        alterado = caminho.read_bytes()
        with patch.object(avaliacao.joblib, "load", side_effect=AssertionError("Não chegar aos modelos")), self.assertRaises(ValueError):
            self.executar()
        self.assertEqual(caminho.read_bytes(), alterado)

    def test_teste_preserva_indices_e_exclui_perfis_do_treino(self):
        dados = pd.DataFrame({"x": np.arange(12), "alvo": [0, 1] * 6})
        dobras = np.array([0, 1, 2, 3, 3, 2, 1, 0, 1, 2, 3, 0])
        indices = pd.DataFrame({"indice_linha": np.arange(12), "perfil": np.arange(12),
                                "conjunto": np.where(dobras == 0, "teste", "treino"), "dobra_validacao": dobras})
        treino = separar_treino(dados, "alvo", indices)
        teste = avaliacao.separar_teste(dados, "alvo", indices, treino)
        np.testing.assert_array_equal(teste["indices_originais"], [0, 7, 11])
        np.testing.assert_array_equal(teste["X"]["x"], [0, 7, 11])
        np.testing.assert_array_equal(teste["y"], [0, 1, 1])
        self.assertEqual(np.intersect1d(treino["perfis"], teste["perfis"]).size, 0)
        indices.loc[0, "perfil"] = indices.loc[1, "perfil"]
        with self.assertRaises(ValueError):
            avaliacao.separar_teste(dados, "alvo", indices, treino)


if __name__ == "__main__":
    unittest.main()

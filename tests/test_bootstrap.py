"""Confere reamostragem de perfis inteiros e métricas com previsões fixas."""

from contextlib import ExitStack, redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import bootstrap
from sklearn.metrics import confusion_matrix, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import comparar_bootstrap as comparacao


def exemplo():
    return pd.DataFrame({"indice_linha": np.arange(8) * 3 + 1,
        "perfil": [10, 10, 20, 30, 30, 30, 40, 40], "classe_real": [0, 1, 0, 0, 1, 1, 0, 1],
        "previsao_A": [0, 0, 1, 1, 1, 1, 0, 0], "previsao_B": [0, 0, 0, 0, 0, 0, 1, 1]})


class TestBootstrap(unittest.TestCase):
    def test_contagens_equivalem_a_repetir_linhas_e_ao_scipy(self):
        tabela = exemplo()
        grupos, contagens = comparacao.agregar_perfis(tabela)
        self.assertEqual(grupos["perfil"].tolist(), [10, 20, 30, 40])
        self.assertEqual(contagens[:, :4].sum(axis=1).tolist(), [2, 1, 3, 2])
        linhas = [np.flatnonzero(tabela["perfil"].eq(p).to_numpy()) for p in grupos["perfil"]]
        def estatistica(sorteados):
            indices = np.concatenate([linhas[int(i)] for i in sorteados])
            parte = tabela.iloc[indices]
            a, b = [f1_score(parte["classe_real"], parte[coluna], labels=[0, 1], average="macro", zero_division=0) for coluna in ["previsao_A", "previsao_B"]]
            return a - b
        resultados = comparacao.simular(contagens, 128, 42)
        rng = np.random.default_rng(42)
        for rodada in range(128):
            sorteados = rng.integers(0, 4, size=4, dtype=np.int64)
            indices = np.concatenate([linhas[i] for i in sorteados])
            parte = tabela.iloc[indices]
            self.assertEqual(resultados.iloc[rodada]["n_linhas"], len(parte))
            for modelo in ["A", "B"]:
                matriz = confusion_matrix(parte["classe_real"], parte[f"previsao_{modelo}"], labels=[0, 1]).ravel()
                np.testing.assert_array_equal(resultados.loc[rodada, [f"{c}_{modelo}" for c in ["vn", "fp", "fn", "vp"]]].to_numpy(int), matriz)
            self.assertAlmostEqual(resultados.iloc[rodada]["diferenca_A_menos_B"], estatistica(sorteados))
        referencia = bootstrap((np.arange(4),), estatistica, vectorized=False, paired=True,
            n_resamples=128, batch=128, method="percentile", rng=np.random.default_rng(42))
        np.testing.assert_allclose(resultados["diferenca_A_menos_B"], referencia.bootstrap_distribution, rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.quantile(resultados["diferenca_A_menos_B"], [.025, .975], method="linear"), referencia.confidence_interval, rtol=0, atol=1e-12)
        self.assertGreater(resultados["n_linhas"].nunique(), 1)

    def test_previsoes_identicas_e_sorteios_sem_uma_classe(self):
        tabela = pd.DataFrame({"indice_linha": [0, 1, 2], "perfil": [5, 5, 9],
                              "classe_real": [0, 0, 1], "previsao_A": [0, 0, 1], "previsao_B": [0, 0, 1]})
        _, contagens = comparacao.agregar_perfis(tabela)
        resultados = comparacao.simular(contagens, 500, 42)
        np.testing.assert_array_equal(resultados["diferenca_A_menos_B"], np.zeros(500))
        self.assertEqual(len(resultados), 500)
        self.assertGreater((~resultados["ambas_classes"]).sum(), 0)
        self.assertAlmostEqual(float(comparacao.f1_macro_contagens([0, 0, 0, 1])), .5)
        self.assertAlmostEqual(float(comparacao.f1_macro_contagens([0, 0, 0, 0])), 0.)

    def test_executar_sem_modelos_reutilizar_e_recusar_arquivo_alterado(self):
        tabela = exemplo()
        contexto = {"formato": 1, "base": "cdc", "origem": "dados ficticios de verificacao",
            "comparacao": {"metodo_a": "regressao_logistica", "metodo_b": "svm_rbf", "diferenca_planejada": "F1 macro de A menos F1 macro de B"},
            "protocolo": comparacao.BOOTSTRAP_POSTERIOR, "n_teste": 8, "perfis_teste": 4}
        with tempfile.TemporaryDirectory() as pasta, ExitStack() as bloqueios:
            saida = Path(pasta) / "saida"
            bloqueios.enter_context(patch.object(comparacao, "carregar_comparacao", return_value=(tabela, contexto)))
            for nome in ["joblib.load", "sklearn.pipeline.Pipeline.fit", "sklearn.pipeline.Pipeline.predict"]:
                bloqueios.enter_context(patch(nome, side_effect=AssertionError("Não carregar, ajustar ou prever")))
            with redirect_stdout(io.StringIO()):
                comparacao.executar("cdc", saida)
            resumo = pd.read_csv(saida / "resumo.csv").iloc[0]
            self.assertEqual(resumo["n_reamostragens"], 5000)
            self.assertEqual(resumo["semente"], 42)
            self.assertFalse(resumo["previsoes_identicas"])
            self.assertEqual(comparacao.ler_json(saida / "metadados.json")["novos_ajustes_ou_previsoes"], False)
            antes = {p.name: p.read_bytes() for p in saida.iterdir()}
            with patch.object(comparacao, "simular", side_effect=AssertionError("Não repetir")), patch.object(comparacao, "desenhar", side_effect=AssertionError("Não regravar")), redirect_stdout(io.StringIO()):
                comparacao.executar("cdc", saida)
            self.assertEqual(antes, {p.name: p.read_bytes() for p in saida.iterdir()})
            arquivo = saida / "reamostragens.csv"
            arquivo.write_text(arquivo.read_text() + "incompleto\n", encoding="utf-8")
            alterado = arquivo.read_bytes()
            with self.assertRaises(ValueError), redirect_stdout(io.StringIO()):
                comparacao.executar("cdc", saida)
            self.assertEqual(arquivo.read_bytes(), alterado)

    def test_rejeita_indices_duplicados_rotulos_invalidos_e_pares_incompativeis(self):
        for campo, valor in [("indice_linha", 1), ("classe_real", 2), ("perfil", None)]:
            tabela = exemplo()
            tabela.loc[1, campo] = valor
            with self.assertRaises(ValueError):
                comparacao.agregar_perfis(tabela)
        _, contagens = comparacao.agregar_perfis(exemplo())
        contagens[0, 0] += 1
        with self.assertRaises(AssertionError):
            comparacao.simular(contagens, 10, 42)


if __name__ == "__main__":
    unittest.main()

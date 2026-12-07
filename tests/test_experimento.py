"""Confere métricas e correspondência dos índices de treino em exemplos pequenos."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from avaliar_referencia import avaliar_base
from dados_experimento import avaliar_previsoes, separar_treino


class TestMetricas(unittest.TestCase):
    def test_contagens_assimetricas_distinguem_precisao_e_revocacao(self):
        reais = [0] * 5 + [1] * 5
        previstas = [0, 0, 0, 0, 1, 0, 0, 1, 1, 1]
        m = avaliar_previsoes(reais, previstas)
        self.assertEqual([m[c] for c in ["vn", "fp", "fn", "vp"]], [4, 1, 2, 3])
        self.assertAlmostEqual(m["precisao_1"], 3 / 4)
        self.assertAlmostEqual(m["revocacao_1"], 3 / 5)
        self.assertAlmostEqual(m["f1_1"], 2 / 3)
        self.assertAlmostEqual(m["f1_0"], 8 / 11)
        self.assertAlmostEqual(m["f1_macro"], 23 / 33)
        self.assertAlmostEqual(m["acuracia"], 7 / 10)

    def test_sempre_zero_distingue_precisao_indefinida_de_f1_definido(self):
        m = avaliar_previsoes([0] * 8 + [1] * 2, [0] * 10)
        self.assertFalse(m["precisao_1_definida"])
        self.assertTrue(m["revocacao_1_definida"])
        self.assertTrue(m["f1_1_definido"])
        self.assertEqual(m["precisao_1"], 0)
        self.assertEqual(m["f1_1"], 0)
        self.assertAlmostEqual(m["f1_macro"], 4 / 9)

    def test_recusa_vetores_incompativeis_ou_rotulos_invalidos(self):
        for reais, previstas in [([], []), ([0], [0, 1]), ([[0]], [[0]]), ([2], [0])]:
            with self.subTest(reais=reais, previstas=previstas):
                with self.assertRaises(ValueError):
                    avaliar_previsoes(reais, previstas)


class TestTreino(unittest.TestCase):
    def setUp(self):
        self.dados = pd.DataFrame({"x": np.arange(12), "alvo": [0, 1] * 6})
        dobras = np.array([0, 1, 2, 3, 3, 2, 1, 0, 1, 2, 3, 0])
        self.indices = pd.DataFrame({
            "indice_linha": np.arange(12), "perfil": np.arange(12),
            "conjunto": np.where(dobras == 0, "teste", "treino"),
            "dobra_validacao": dobras,
        })

    def test_cv_usa_posicoes_locais_sem_incluir_teste(self):
        treino = separar_treino(self.dados, "alvo", self.indices)
        esperados = [1, 2, 3, 4, 5, 6, 8, 9, 10]
        np.testing.assert_array_equal(treino["indices_originais"], esperados)
        np.testing.assert_array_equal(treino["X"]["x"], esperados)
        cobertura = np.zeros(len(esperados), dtype=int)
        for rodada, (ajuste, validacao) in enumerate(treino["cv"], start=1):
            self.assertFalse(np.intersect1d(ajuste, validacao).size)
            self.assertEqual(len(ajuste) + len(validacao), len(esperados))
            np.testing.assert_array_equal(treino["dobras"][validacao], rodada)
            cobertura[validacao] += 1
        np.testing.assert_array_equal(cobertura, 1)

    def test_referencia_aprende_maioria_no_ajuste_de_cada_rodada(self):
        # No treino completo há cinco zeros e quatro uns. A maioria na rodada 2
        # é 1, pois seu ajuste tem dois zeros e três uns.
        self.indices.loc[6, "dobra_validacao"] = 2
        self.dados.loc[[1, 2, 3, 4, 5, 6, 8, 9, 10], "alvo"] = [0, 0, 0, 1, 0, 0, 1, 1, 1]
        treino = separar_treino(self.dados, "alvo", self.indices)
        metricas, resumo, previsoes = avaliar_base("ficticia", treino)
        self.assertEqual(metricas["classe_prevista"].tolist(), [0, 1, 0, 0])
        self.assertEqual(len(previsoes), 9)
        self.assertFalse(previsoes["indice_linha"].isin([0, 7, 11]).any())
        self.assertAlmostEqual(resumo["f1_macro"], metricas.iloc[:3]["f1_macro"].mean())


if __name__ == "__main__":
    unittest.main()

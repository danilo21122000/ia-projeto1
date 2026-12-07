"""Verifica propriedades das divisões com dados fictícios, sem treinar modelos."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from preparar_divisoes import conferir_indices, criar_indices, identificar_perfis


class TestDivisoes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        linhas = []
        for perfil in range(30):
            repeticoes = 2 if perfil == 0 else 1 + perfil % 3
            for ocorrencia in range(repeticoes):
                # O perfil 0 tem duas classes; o alvo não pode separar esse grupo.
                rotulo = ocorrencia if perfil == 0 else perfil % 2
                linhas.append({"x1": perfil, "x2": perfil % 4, "alvo": rotulo})
        cls.dados = pd.DataFrame(linhas)
        cls.tabela = criar_indices(cls.dados, "alvo")
        cls.y = cls.dados["alvo"].to_numpy()
        cls.perfis = identificar_perfis(cls.dados, "alvo")

    def test_preserva_linhas_e_perfis_com_classes_diferentes(self):
        pd.testing.assert_series_equal(
            self.tabela["indice_linha"], pd.Series(np.arange(len(self.dados)), name="indice_linha"),
        )
        destinos = self.dados[["x1", "x2"]].assign(
            destino=self.tabela["dobra_validacao"].to_numpy(),
        )
        self.assertTrue(destinos.groupby(["x1", "x2"])["destino"].nunique().eq(1).all())
        self.assertEqual(self.dados.loc[self.dados.x1.eq(0), "alvo"].nunique(), 2)
        self.assertEqual(self.tabela.loc[self.dados.x1.eq(0), "perfil"].nunique(), 1)
        conferir_indices(self.tabela, self.y, self.perfis)

    def test_mesmos_dados_e_semente_reproduzem_divisao(self):
        original = self.dados.copy(deep=True)
        repetida = criar_indices(self.dados, "alvo")
        pd.testing.assert_frame_equal(repetida, self.tabela)
        pd.testing.assert_frame_equal(self.dados, original)

    def test_recusa_perfil_dividido(self):
        alterada = self.tabela.copy()
        linha = self.dados.index[self.dados.x1.eq(0)][0]
        nova_dobra = (int(alterada.loc[linha, "dobra_validacao"]) + 1) % 4
        alterada.loc[linha, "dobra_validacao"] = nova_dobra
        alterada.loc[linha, "conjunto"] = "teste" if nova_dobra == 0 else "treino"
        with self.assertRaisesRegex(ValueError, "perfil compartilhado"):
            conferir_indices(alterada, self.y, self.perfis)

    def test_recusa_indice_repetido_e_linha_ausente(self):
        alterada = self.tabela.copy()
        alterada.loc[1, "indice_linha"] = 0
        with self.assertRaisesRegex(ValueError, "não cobrem todas as linhas"):
            conferir_indices(alterada, self.y, self.perfis)

    def test_recusa_avaliacao_sem_uma_das_classes(self):
        y_alterado = self.y.copy()
        y_alterado[self.tabela["dobra_validacao"].eq(0).to_numpy()] = 0
        with self.assertRaisesRegex(ValueError, "Falta uma das classes"):
            conferir_indices(self.tabela, y_alterado, self.perfis)


if __name__ == "__main__":
    unittest.main()

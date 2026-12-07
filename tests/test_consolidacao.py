"""Verifica seleção por validação e recusa de resultados inconsistentes."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import consolidar_validacao as consolidacao
from dados_experimento import avaliar_previsoes
from preparar_divisoes import assinatura


class TestConsolidacao(unittest.TestCase):
    def test_selecao_preserva_precisao_e_ordem_no_empate(self):
        valores = [0.60000000001, 0.60000000002, 0.60000000002]
        busca = pd.DataFrame({**{f"f1_macro_dobra_{i}": valores for i in range(1, 4)},
                              "media_validacao_f1_macro": valores,
                              "desvio_padrao_validacao_f1_macro": [0., 0., 0.]})
        self.assertEqual(consolidacao.selecionar_candidato(busca), 1)
        with tempfile.TemporaryDirectory() as pasta:
            caminho = Path(pasta) / "busca.csv"
            busca.to_csv(caminho, index=False)
            relida = consolidacao.ler_csv(caminho)
            self.assertEqual(relida["media_validacao_f1_macro"].tolist(), valores)
            self.assertEqual(consolidacao.selecionar_candidato(relida), 1)
        busca.loc[0, "media_validacao_f1_macro"] = 0.9
        with self.assertRaises(AssertionError):
            consolidacao.selecionar_candidato(busca)

    def test_ordenacao_usa_validacao_e_exige_oito_resultados(self):
        linhas = []
        for base in consolidacao.BASES:
            for i, metodo in enumerate(consolidacao.METODOS):
                linhas.append({"base": base, "metodo": metodo,
                               "media_validacao_f1_macro": [0.8, 0.7, 0.8, 0.9][i],
                               "f1_macro_treino_completo": [1., 1., 1., 0.9][i]})
        tabela = consolidacao.ordenar_resultados(list(reversed(linhas)))
        for base in consolidacao.BASES:
            parte = tabela.loc[tabela["base"].eq(base)]
            self.assertEqual(parte["metodo"].tolist(), ["knn", "regressao_logistica", "svm_rbf", "svm_linear"])
            self.assertEqual(parte["ordem_validacao"].tolist(), [1, 2, 3, 4])
        with self.assertRaises(ValueError):
            consolidacao.ordenar_resultados(linhas[:-1])

    def test_contagens_conferem_metricas_e_denominador_zero(self):
        for previstas in [[0, 0, 0, 0], [0, 1, 0, 1]]:
            medidas = avaliar_previsoes([0, 0, 0, 1], previstas)
            conferidas = consolidacao.medidas_da_matriz(medidas)
            for campo in consolidacao.METRICAS:
                self.assertAlmostEqual(medidas[campo], conferidas[campo])
        medidas["f1_macro"] = 0.9
        with self.assertRaises(AssertionError):
            consolidacao.medidas_da_matriz(medidas)

    def test_arquivo_alterado_e_recusado_sem_sobrescrever(self):
        with tempfile.TemporaryDirectory() as pasta:
            raiz = Path(pasta)
            artefato = raiz / "resultado.csv"
            artefato.write_text("escore\n0.7\n", encoding="utf-8")
            manifesto = raiz / "metadados.json"
            manifesto.write_text(json.dumps({"artefatos_sha256": {artefato.name: assinatura(artefato)}}), encoding="utf-8")
            with patch.object(consolidacao, "PROJETO", raiz):
                entradas = {}
                consolidacao.conferir_manifesto(raiz, manifesto.name, entradas)
                self.assertEqual(entradas[artefato.name], assinatura(artefato))
                artefato.write_text("escore\n0.9\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    consolidacao.conferir_manifesto(raiz, manifesto.name, {})
                with self.assertRaises(ValueError):
                    consolidacao.executar(raiz)
                self.assertEqual(artefato.read_text(encoding="utf-8"), "escore\n0.9\n")


if __name__ == "__main__":
    unittest.main()

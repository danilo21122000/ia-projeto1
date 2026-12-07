"""Confere intervalos salvos, seleção anterior ao teste e preservação de arquivos."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import comparar_bootstrap as bootstrap
import consolidar_resultados_finais as final


class TestResultadosFinais(unittest.TestCase):
    def test_confere_intervalo_salvo_e_recusa_limites_inconsistentes(self):
        tabela = pd.DataFrame({"indice_linha": np.arange(8), "perfil": [1, 1, 2, 3, 3, 3, 4, 4],
            "classe_real": [0, 1, 0, 0, 1, 1, 0, 1],
            "previsao_A": [0, 0, 1, 1, 1, 1, 0, 0], "previsao_B": [0, 0, 0, 0, 0, 0, 1, 1]})
        contexto = {"base": "cdc", "n_teste": 8, "perfis_teste": 4,
            "comparacao": {"metodo_a": "regressao_logistica", "metodo_b": "svm_rbf", "diferenca_planejada": "F1 macro de A menos F1 macro de B"},
            "protocolo": {**bootstrap.BOOTSTRAP_POSTERIOR, "n_reamostragens": 128}}
        with tempfile.TemporaryDirectory() as pasta:
            saida = Path(pasta) / "bootstrap"
            with patch.object(bootstrap, "carregar_comparacao", return_value=(tabela, contexto)), redirect_stdout(io.StringIO()):
                bootstrap.executar("cdc", saida)
            with patch.object(bootstrap, "simular", side_effect=AssertionError("Não sortear novamente")):
                resumo, _ = final.conferir_bootstrap(saida, tabela, contexto)
            self.assertEqual(resumo["n_reamostragens"], 128)
            self.assertEqual(resumo["metodo_a"], "regressao_logistica")
            resumo_csv = pd.read_csv(saida / "resumo.csv")
            resumo_csv.loc[0, "limite_inferior_95"] = -0.99
            resumo_csv.to_csv(saida / "resumo.csv", index=False)
            with self.assertRaises(ValueError):
                final.conferir_bootstrap(saida, tabela, contexto)
            # Mesmo com a assinatura atualizada, um limite incompatível é recusado.
            meta = final.ler_json(saida / "metadados.json")
            meta["artefatos_sha256"]["resumo.csv"] = final.assinatura(saida / "resumo.csv")
            (saida / "metadados.json").write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaises(AssertionError):
                final.conferir_bootstrap(saida, tabela, contexto)

    def test_consolidacao_preserva_selecao_empates_e_arquivos(self):
        linhas, comparacoes = [], []
        for base in final.BASES:
            for metodo in final.ORDEM:
                escolhido = metodo == ("regressao_logistica" if base == "cdc" else "svm_rbf")
                teste = 1. if metodo in ["svm_rbf", "knn"] else .7
                linhas.append({"base": base, "metodo": metodo, "selecionado_pela_validacao": escolhido,
                    "f1_macro_treino": .9, "f1_macro_validacao": .85 if escolhido else .8,
                    "f1_macro_teste": teste, "f1_1_teste": teste})
            comparacoes.append({"base": base, "diferenca_observada_A_menos_B": 0.,
                                "limite_inferior_95": 0., "limite_superior_95": 0.})
        resumo = pd.DataFrame(linhas)
        tabelas = (resumo, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(comparacoes), {"origem": "exemplo ficticio"})
        with tempfile.TemporaryDirectory() as pasta:
            saida = Path(pasta) / "saida"
            def desenhar(destino, _):
                for nome in final.ARQUIVOS[-2:]:
                    (destino / nome).write_bytes(b"figura ficticia")
            with patch.object(final, "preparar_tabelas", return_value=tabelas), patch.object(final, "desenhar", side_effect=desenhar):
                texto = io.StringIO()
                with redirect_stdout(texto):
                    final.executar(saida)
                self.assertIn("Método selecionado pela validação: Regressão logística.", texto.getvalue())
                self.assertIn("Maior F1 macro observado no teste: SVM RBF, KNN.", texto.getvalue())
                antes = {p.name: p.read_bytes() for p in saida.iterdir()}
                gravado = pd.read_csv(saida / "resumo_final.csv")
                self.assertEqual(gravado.loc[gravado["base"].eq("cdc") & gravado["selecionado_pela_validacao"], "metodo"].item(), "regressao_logistica")
                with patch.object(final, "desenhar", side_effect=AssertionError("Não regravar")), redirect_stdout(io.StringIO()):
                    final.executar(saida)
                self.assertEqual(antes, {p.name: p.read_bytes() for p in saida.iterdir()})
                (saida / "resumo_final.csv").write_text("alterado", encoding="utf-8")
                with self.assertRaises(ValueError):
                    final.executar(saida)


if __name__ == "__main__":
    unittest.main()

"""Calcula estatísticas descritivas das quatro entradas de Bank Note Authentication."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd


PROJETO = Path(__file__).resolve().parents[1]
ARQUIVO = PROJETO / "data" / "raw" / "BankNote_Authentication.csv"
COLUNAS = ["variance", "skewness", "curtosis", "entropy"]
ALVO = "class"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--saida",
        type=Path,
        default=PROJETO / "results" / "estatisticas" / "cedulas_resumo.csv",
        help="Caminho do CSV de estatísticas gerado pelo programa.",
    )
    args = parser.parse_args()

    if not ARQUIVO.is_file():
        print(f"Arquivo não encontrado: {ARQUIVO}")
        return 1
    if args.saida.resolve().is_relative_to(ARQUIVO.parent.resolve()):
        print("Grave o resumo fora de data/raw para preservar os dados originais.")
        return 1

    dados = pd.read_csv(ARQUIVO)
    if dados.columns.tolist() != COLUNAS + [ALVO]:
        print("O cabeçalho difere do esperado para BankNote_Authentication.csv.")
        print("Confira o arquivo baixado antes de calcular as estatísticas.")
        return 1
    selecionados = dados[COLUNAS]

    if not all(pd.api.types.is_numeric_dtype(tipo) for tipo in selecionados.dtypes):
        print("Há uma coluna de entrada que não foi reconhecida como numérica.")
        print("Examine seus valores antes de calcular as estatísticas.")
        return 1
    if not np.isfinite(selecionados.to_numpy()).all():
        print("Há valores ausentes ou infinitos nas colunas selecionadas.")
        print("Examine sua origem antes de calcular as estatísticas.")
        return 1

    # As quatro entradas são resumidas separadamente; o alvo não entra na conta.
    resumo = pd.DataFrame(
        {
            "n": selecionados.count(),
            "media": selecionados.mean(),
            "mediana": selecionados.median(),
            "variancia_amostral": selecionados.var(ddof=1),
            "desvio_padrao_amostral": selecionados.std(ddof=1),
            "minimo": selecionados.min(),
            "maximo": selecionados.max(),
        }
    )
    resumo.index.name = "variavel"

    print("Bank Note Authentication — estatísticas descritivas")
    print(f"Arquivo lido: {ARQUIVO.name}")
    print(f"Observações consideradas: {len(dados)} (todas as linhas do arquivo)")
    print("Variância e desvio padrão amostrais com ddof=1.")
    print("\nResumo (quatro casas decimais apenas na exibição):")
    print(resumo.to_string(float_format="%.4f"))
    print("\nOs nomes dos atributos são preservados conforme o CSV.")
    print("variance é uma entrada; variancia_amostral descreve cada coluna.")
    print("A documentação da base não especifica unidades físicas para as entradas.")

    # A formatação do terminal não reduz a precisão da tabela gravada.
    args.saida.parent.mkdir(parents=True, exist_ok=True)
    resumo.to_csv(args.saida)
    print(f"\nResumo salvo em: {args.saida}")
    print("O arquivo original foi apenas lido. Nenhum modelo foi treinado.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

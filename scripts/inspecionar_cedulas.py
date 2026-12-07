"""Apresenta a estrutura do CSV Bank Note Authentication obtido no Kaggle."""

from pathlib import Path
import sys

import pandas as pd


PROJETO = Path(__file__).resolve().parents[1]
ARQUIVO = PROJETO / "data" / "raw" / "BankNote_Authentication.csv"
ALVO = "class"
COLUNAS_ESPERADAS = ["variance", "skewness", "curtosis", "entropy", ALVO]


def main():
    if not ARQUIVO.is_file():
        print(f"Arquivo não encontrado: {ARQUIVO}")
        print("Extraia o CSV indicado no README para data/raw antes da inspeção.")
        return 1

    # O cabeçalho do CSV fornece os nomes das colunas da tabela.
    dados = pd.read_csv(ARQUIVO)
    if dados.columns.tolist() != COLUNAS_ESPERADAS:
        print("O cabeçalho difere do esperado para este arquivo.")
        print(f"Esperado: {COLUNAS_ESPERADAS}")
        print(f"Obtido:   {dados.columns.tolist()}")
        print("Confira o arquivo baixado antes de continuar.")
        return 1

    # X contém as quatro entradas; y contém o rótulo fornecido pela base.
    X = dados.drop(columns=[ALVO])
    y = dados[ALVO]
    if y.isna().any() or set(y.unique()) != {0, 1}:
        print("O alvo não corresponde aos dois rótulos esperados: 0 e 1.")
        print("Confira os valores da coluna class antes de continuar.")
        return 1

    print(f"Arquivo lido: {ARQUIVO.name}")
    print(f"Linhas da tabela: {dados.shape[0]}")
    print(f"Colunas da tabela: {dados.shape[1]} (incluindo o alvo)")
    print(f"Formato de X: {X.shape}")
    print(f"Formato de y: {y.shape}")
    print(f"Coluna-alvo: {ALVO}")

    print("\nColunas e tipos de armazenamento após a leitura:")
    for numero, (coluna, tipo) in enumerate(dados.dtypes.items(), start=1):
        print(f"  {numero:02d}. {coluna}: {tipo}")

    # head limita apenas a exibição; a tabela inteira permanece em dados.
    print("\nPrimeiras cinco linhas:")
    print(dados.head().to_string(index=False))

    print("\nDistribuição dos rótulos do alvo:")
    for rotulo, quantidade in y.value_counts().sort_index().items():
        percentual = 100 * quantidade / len(y)
        print(f"  Rótulo {rotulo}: {quantidade} observações ({percentual:.2f}%)")

    faltantes = int(dados.isna().sum().sum())
    print(f"\nCélulas reconhecidas como ausentes pelo leitor: {faltantes}")
    print("\nInspeção concluída. O arquivo original foi apenas lido.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

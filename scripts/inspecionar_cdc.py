"""Confere e apresenta a estrutura do CDC Diabetes, OpenML 46841, versão 2."""

from hashlib import md5
from pathlib import Path
import sys

import pandas as pd
from scipy.io import arff


PROJETO = Path(__file__).resolve().parents[1]
ARQUIVO = PROJETO / "data" / "raw" / "cdc_diabetes.arff"
MD5_ESPERADO = "cf5cca758dd780794493e4844d9d93e0"
ALVO = "Diabetes_binary"


def main():
    if not ARQUIVO.is_file():
        print(f"Arquivo não encontrado: {ARQUIVO}")
        print("Conclua o download indicado no README antes de executar a inspeção.")
        return 1

    # A assinatura identifica a versão do arquivo antes da leitura da tabela.
    assinatura = md5(ARQUIVO.read_bytes()).hexdigest()
    if assinatura != MD5_ESPERADO:
        print("A assinatura do arquivo difere da esperada para esta versão.")
        print(f"Esperada: {MD5_ESPERADO}")
        print(f"Obtida:   {assinatura}")
        print("Confira a origem e a integridade do download antes de continuar.")
        return 1

    print("MD5 conferido: arquivo correspondente ao OpenML 46841, versão 2.")

    # SciPy lê a estrutura ARFF; pandas representa os registros como uma tabela.
    registros, metadados = arff.loadarff(ARQUIVO)
    dados = pd.DataFrame(registros)

    # O leitor entrega o alvo nominal como bytes. A conversão preserva 0 e 1.
    dados[ALVO] = dados[ALVO].str.decode("ascii").astype("int64")

    # X contém as entradas; y contém a resposta que se pretende prever.
    X = dados.drop(columns=[ALVO])
    y = dados[ALVO]

    print(f"\nNome registrado no ARFF: {metadados.name}")
    print(f"Linhas da tabela: {dados.shape[0]}")
    print(f"Colunas da tabela: {dados.shape[1]} (incluindo o alvo)")
    print(f"Formato de X: {X.shape}")
    print(f"Formato de y: {y.shape}")
    print(f"Coluna-alvo: {ALVO}")

    print("\nColunas e tipos de armazenamento após a leitura:")
    for numero, (coluna, tipo) in enumerate(dados.dtypes.items(), start=1):
        print(f"  {numero:02d}. {coluna}: {tipo}")

    # O recorte limita apenas a impressão; todas as colunas continuam em dados.
    colunas_exibidas = ["HighBP", "BMI", "Age", ALVO]
    print("\nPrimeiras cinco linhas (quatro colunas selecionadas para exibição):")
    print(dados[colunas_exibidas].head().to_string(index=False))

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

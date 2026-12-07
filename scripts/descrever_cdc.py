"""Calcula estatísticas descritivas de três atributos do CDC, OpenML 46841 v2."""

import argparse
from hashlib import md5
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.io import arff


PROJETO = Path(__file__).resolve().parents[1]
ARQUIVO = PROJETO / "data" / "raw" / "cdc_diabetes.arff"
MD5_ESPERADO = "cf5cca758dd780794493e4844d9d93e0"
COLUNAS = ["BMI", "MentHlth", "PhysHlth"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--saida",
        type=Path,
        default=PROJETO / "results" / "estatisticas" / "cdc_resumo.csv",
        help="Caminho do CSV de estatísticas gerado pelo programa.",
    )
    args = parser.parse_args()

    if not ARQUIVO.is_file():
        print(f"Arquivo não encontrado: {ARQUIVO}")
        return 1
    if md5(ARQUIVO.read_bytes()).hexdigest() != MD5_ESPERADO:
        print("O MD5 difere do esperado para o OpenML 46841, versão 2.")
        print("Confira o download antes de calcular as estatísticas.")
        return 1
    if args.saida.resolve() == ARQUIVO.resolve():
        print("O arquivo de saída deve ser diferente do arquivo original.")
        return 1

    registros, _ = arff.loadarff(ARQUIVO)
    dados = pd.DataFrame(registros)
    selecionados = dados[COLUNAS]

    # Evita que os cálculos ignorem silenciosamente um eventual valor ausente.
    if not np.isfinite(selecionados.to_numpy()).all():
        print("Há valores ausentes ou infinitos nas colunas selecionadas.")
        print("Examine sua origem antes de calcular as estatísticas.")
        return 1

    # Cada operação é feita separadamente para cada coluna, usando suas linhas.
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

    print("CDC Diabetes — estatísticas descritivas")
    print("MD5 conferido: OpenML 46841, versão 2.")
    print(f"Observações consideradas: {len(dados)} (todas as linhas do arquivo)")
    print("Cálculos sem ponderação amostral; variância e desvio padrão com ddof=1.")
    print("\nResumo (quatro casas decimais apenas na exibição):")
    print(resumo.to_string(float_format="%.4f"))
    print("\nUnidades: BMI em kg/m²; MentHlth e PhysHlth em dias.")
    print("A variância usa o quadrado da unidade de cada variável.")

    print("\nFrequências dos valores 0 e 30 nas contagens de dias:")
    for coluna in ["MentHlth", "PhysHlth"]:
        for valor in [0, 30]:
            quantidade = int(selecionados[coluna].eq(valor).sum())
            percentual = 100 * quantidade / len(selecionados)
            print(
                f"  {coluna}, {valor:2d} dias: {quantidade} observações"
                f" ({percentual:.2f}%)"
            )

    # O CSV mantém a precisão dos cálculos; a formatação acima é só visual.
    args.saida.parent.mkdir(parents=True, exist_ok=True)
    resumo.to_csv(args.saida)
    print(f"\nResumo salvo em: {args.saida}")
    print("O arquivo original foi apenas lido. Nenhum modelo foi treinado.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

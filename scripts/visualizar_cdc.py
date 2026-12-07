"""Gera distribuições de BMI, MentHlth e PhysHlth no CDC, OpenML 46841 v2."""

import argparse
from hashlib import md5
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd
from scipy.io import arff


PROJETO = Path(__file__).resolve().parents[1]
PASTA_ORIGINAL = PROJETO / "data" / "raw"
ARQUIVO = PASTA_ORIGINAL / "cdc_diabetes.arff"
MD5_ESPERADO = "cf5cca758dd780794493e4844d9d93e0"
COLUNAS = ["BMI", "MentHlth", "PhysHlth"]
COR_BARRAS = "#4178A8"
COR_MEDIA = "#B84B14"
COR_MEDIANA = "#262626"


def formatar_contagem(valor, _):
    return f"{valor:,.0f}".replace(",", ".")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--saida",
        type=Path,
        default=PROJETO / "results" / "figuras",
        help="Pasta de destino dos arquivos PNG e PDF.",
    )
    args = parser.parse_args()
    saida = args.saida.resolve()

    if saida.is_relative_to(PASTA_ORIGINAL.resolve()):
        print("Use uma pasta de saída fora de data/raw para preservar os originais.")
        return 1
    if not ARQUIVO.is_file():
        print(f"Arquivo não encontrado: {ARQUIVO}")
        return 1
    if md5(ARQUIVO.read_bytes()).hexdigest() != MD5_ESPERADO:
        print("O MD5 difere do esperado para o OpenML 46841, versão 2.")
        print("Confira o download antes de gerar os gráficos.")
        return 1

    registros, _ = arff.loadarff(ARQUIVO)
    selecionados = pd.DataFrame(registros)[COLUNAS]
    if not np.isfinite(selecionados.to_numpy()).all():
        print("Há valores ausentes ou infinitos nas colunas selecionadas.")
        return 1
    n = len(selecionados)

    fig, eixos = plt.subplots(1, 3, figsize=(14, 5.5))
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.25, top=0.77, wspace=0.32)
    fig.suptitle("CDC Diabetes — distribuições de três atributos", y=0.96, fontsize=16)
    fig.text(
        0.5, 0.89,
        f"{formatar_contagem(n, None)} observações · arquivo completo · sem ponderação",
        ha="center", fontsize=11, color="#444444",
    )

    print("CDC Diabetes — gráficos de distribuição")
    print("MD5 conferido: OpenML 46841, versão 2.")
    print(f"Observações consideradas em cada gráfico: {n}")

    for eixo, coluna in zip(eixos, COLUNAS):
        valores = selecionados[coluna]
        if coluna == "BMI":
            # Cada intervalo tem largura 5: [10, 15), [15, 20), ..., [95, 100].
            limites = np.arange(10, 105, 5)
            contagens, _, _ = eixo.hist(
                valores, bins=limites, color=COR_BARRAS,
                edgecolor="white", linewidth=0.6,
            )
            eixo.set_xlim(10, 100)
            eixo.set_xticks([10, 25, 40, 55, 70, 85, 100])
            eixo.set_title("BMI (IMC)", fontsize=12, pad=10)
            eixo.set_xlabel("Índice de massa corporal (kg/m²)")
        else:
            # Uma barra para cada número inteiro de dias, incluindo os zeros.
            if not (valores.between(0, 30) & valores.eq(np.floor(valores))).all():
                plt.close(fig)
                print(f"Há contagens de dias inválidas em {coluna}.")
                return 1
            contagens = valores.value_counts().reindex(range(31), fill_value=0)
            eixo.bar(
                contagens.index, contagens.to_numpy(), width=0.85,
                color=COR_BARRAS, edgecolor="white", linewidth=0.3,
            )
            eixo.set_xlim(-1, 31)
            eixo.set_xticks(range(0, 31, 5))
            eixo.set_title(coluna, fontsize=12, pad=10)
            eixo.set_xlabel("Dias nos últimos 30 dias")

        # Confere que os intervalos e as barras incluem todas as observações.
        total_contado = int(np.sum(contagens))
        if total_contado != n:
            plt.close(fig)
            print(f"O gráfico de {coluna} não abrange todas as observações.")
            return 1
        print(f"  {coluna}: soma das contagens = {total_contado}")

        eixo.axvline(valores.mean(), color=COR_MEDIA, linewidth=1.7, zorder=4)
        eixo.axvline(
            valores.median(), color=COR_MEDIANA,
            linestyle="--", linewidth=1.7, zorder=5,
        )
        eixo.set_ylabel("Número de observações")
        eixo.yaxis.set_major_formatter(FuncFormatter(formatar_contagem))
        eixo.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        eixo.set_axisbelow(True)
        eixo.grid(axis="y", color="#DDDDDD", linewidth=0.6)
        eixo.spines[["top", "right"]].set_visible(False)

    # A mesma escala vertical permite comparar diretamente as contagens de dias.
    limite_dias = max(eixos[1].get_ylim()[1], eixos[2].get_ylim()[1])
    for eixo in eixos[1:]:
        eixo.set_ylim(0, limite_dias)

    fig.legend(
        handles=[
            Line2D([0], [0], color=COR_MEDIA, linewidth=1.7, label="Média"),
            Line2D([0], [0], color=COR_MEDIANA, linestyle="--", linewidth=1.7, label="Mediana"),
        ],
        loc="lower center", bbox_to_anchor=(0.5, 0.09), ncol=2, frameon=False,
    )
    fig.text(
        0.5, 0.045,
        "Fonte: OpenML 46841, versão 2. BMI: intervalos de 5 kg/m². Contagens de dias: uma barra por valor inteiro.",
        ha="center", fontsize=9, color="#444444",
    )

    saida.mkdir(parents=True, exist_ok=True)
    for extensao in ["png", "pdf"]:
        destino = saida / f"cdc_distribuicoes.{extensao}"
        fig.savefig(destino, dpi=200, facecolor="white")
        print(f"Figura salva em: {destino}")
    plt.close(fig)
    print("Eixos verticais em escala linear; nenhuma observação foi removida.")
    print("Os arquivos originais foram apenas lidos. Nenhum modelo foi treinado.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

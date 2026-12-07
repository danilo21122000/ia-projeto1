"""Gera histogramas das quatro entradas de Bank Note Authentication."""

import argparse
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd


PROJETO = Path(__file__).resolve().parents[1]
PASTA_ORIGINAL = PROJETO / "data" / "raw"
ARQUIVO = PASTA_ORIGINAL / "BankNote_Authentication.csv"
COLUNAS = ["variance", "skewness", "curtosis", "entropy"]
N_INTERVALOS = 20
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

    dados = pd.read_csv(ARQUIVO)
    if dados.columns.tolist() != COLUNAS + ["class"]:
        print("O cabeçalho difere do esperado para BankNote_Authentication.csv.")
        return 1
    selecionados = dados[COLUNAS]
    if not all(pd.api.types.is_numeric_dtype(tipo) for tipo in selecionados.dtypes):
        print("Há uma coluna de entrada que não foi reconhecida como numérica.")
        return 1
    if selecionados.empty or not np.isfinite(selecionados.to_numpy()).all():
        print("Há valores ausentes ou infinitos, ou a tabela está vazia.")
        return 1
    n = len(selecionados)

    fig, eixos = plt.subplots(2, 2, figsize=(11, 8.5), sharey=True)
    fig.subplots_adjust(
        left=0.085, right=0.98, bottom=0.18, top=0.82, wspace=0.22, hspace=0.43,
    )
    fig.suptitle("Bank Note Authentication — distribuições das entradas", y=0.96, fontsize=15)
    fig.text(
        0.5, 0.91,
        f"{formatar_contagem(n, None)} observações · quatro entradas · escala original",
        ha="center", fontsize=11, color="#444444",
    )

    print("Bank Note Authentication — gráficos de distribuição")
    print(f"Arquivo lido: {ARQUIVO.name}")
    print(f"Observações consideradas em cada gráfico: {n}")
    print(f"Intervalos de igual largura em cada entrada: {N_INTERVALOS}")

    for eixo, coluna in zip(eixos.flat, COLUNAS):
        valores = selecionados[coluna]
        # Cada coluna tem seus próprios limites, do mínimo ao máximo observado.
        contagens, _, _ = eixo.hist(
            valores, bins=N_INTERVALOS, color=COR_BARRAS,
            edgecolor="white", linewidth=0.6,
        )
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
        eixo.set_title(coluna, fontsize=12, pad=8)
        eixo.set_xlabel("Valor do atributo (escala original)")
        eixo.set_ylabel("Número de observações")
        eixo.xaxis.set_major_locator(MaxNLocator(nbins=6))
        eixo.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        eixo.yaxis.set_major_formatter(FuncFormatter(formatar_contagem))
        eixo.set_axisbelow(True)
        eixo.grid(axis="y", color="#DDDDDD", linewidth=0.6)
        eixo.spines[["top", "right"]].set_visible(False)

    fig.legend(
        handles=[
            Line2D([0], [0], color=COR_MEDIA, linewidth=1.7, label="Média"),
            Line2D([0], [0], color=COR_MEDIANA, linestyle="--", linewidth=1.7, label="Mediana"),
        ],
        loc="lower center", bbox_to_anchor=(0.5, 0.075), ncol=2, frameon=False,
    )
    fig.text(
        0.5, 0.04,
        "Fonte: Bank Note Authentication, Kaggle / UCI. Cada painel tem 20 intervalos; os limites variam entre entradas.",
        ha="center", fontsize=9, color="#444444",
    )

    saida.mkdir(parents=True, exist_ok=True)
    for extensao in ["png", "pdf"]:
        destino = saida / f"cedulas_distribuicoes.{extensao}"
        fig.savefig(destino, dpi=200, facecolor="white")
        print(f"Figura salva em: {destino}")
    plt.close(fig)
    print("Escala vertical linear e compartilhada; nenhuma observação foi removida.")
    print("O alvo class não participa dos histogramas.")
    print("O arquivo original foi apenas lido. Nenhum modelo foi treinado.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

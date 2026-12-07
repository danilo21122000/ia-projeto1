"""Confere codificações numéricas e repetições nas bases CDC e cédulas."""

import argparse
from hashlib import md5
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.io import arff


PROJETO = Path(__file__).resolve().parents[1]
PASTA_RAW = PROJETO / "data" / "raw"
MD5_CDC = "cf5cca758dd780794493e4844d9d93e0"
BINARIAS_CDC = [
    "HighBP", "HighChol", "CholCheck", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk", "Sex",
    "Diabetes_binary",
]

# Regras de codificação da tabela preparada; BMI tem uma regra separada.
# Referência: https://archive.ics.uci.edu/api/dataset?id=891
DOMINIOS_CDC = {coluna: {0, 1} for coluna in BINARIAS_CDC}
DOMINIOS_CDC.update(
    {
        "GenHlth": set(range(1, 6)),
        "MentHlth": set(range(0, 31)),
        "PhysHlth": set(range(0, 31)),
        "Age": set(range(1, 14)),
        "Education": set(range(1, 7)),
        "Income": set(range(1, 9)),
    }
)
COLUNAS_CEDULAS = ["variance", "skewness", "curtosis", "entropy", "class"]


def carregar_bases():
    arquivo_cdc = PASTA_RAW / "cdc_diabetes.arff"
    arquivo_cedulas = PASTA_RAW / "BankNote_Authentication.csv"
    if not arquivo_cdc.is_file() or not arquivo_cedulas.is_file():
        raise ValueError("As duas bases devem estar em data/raw; confira o README.")
    if md5(arquivo_cdc.read_bytes()).hexdigest() != MD5_CDC:
        raise ValueError("O MD5 do CDC difere do esperado para OpenML 46841 v2.")

    registros, _ = arff.loadarff(arquivo_cdc)
    cdc = pd.DataFrame(registros)
    if set(cdc.columns) != set(DOMINIOS_CDC) | {"BMI"}:
        raise ValueError("As colunas do CDC diferem das esperadas.")
    cdc["Diabetes_binary"] = cdc["Diabetes_binary"].str.decode("ascii").astype("int64")

    cedulas = pd.read_csv(arquivo_cedulas)
    if cedulas.columns.tolist() != COLUNAS_CEDULAS:
        raise ValueError("O cabeçalho das cédulas difere do esperado.")
    return [
        ("cdc", cdc, "Diabetes_binary", DOMINIOS_CDC, {"BMI"}),
        ("cedulas", cedulas, "class", {"class": {0, 1}}, set()),
    ]


def conferir_valores(dados, dominios, inteiras_positivas):
    verificacoes = []
    for coluna in dados.columns:
        serie = dados[coluna]
        if not pd.api.types.is_numeric_dtype(serie.dtype):
            raise ValueError(f"A coluna {coluna} não foi reconhecida como numérica.")

        vetor = serie.to_numpy()
        finitos = serie[np.isfinite(vetor)]
        if coluna in dominios:
            permitidos = dominios[coluna]
            regra = (
                "0 ou 1" if permitidos == {0, 1}
                else f"inteiro de {min(permitidos)} a {max(permitidos)}"
            )
            fora = ~finitos.isin(permitidos)
        elif coluna in inteiras_positivas:
            regra = "inteiro positivo; sem limite superior adotado"
            fora = ~(finitos.gt(0) & finitos.mod(1).eq(0))
        else:
            regra = "real finito; sem limites adicionais adotados"
            fora = pd.Series(False, index=finitos.index)

        verificacoes.append(
            {
                "variavel": coluna,
                "regra": regra,
                "ausentes": int(serie.isna().sum()),
                "infinitos": int(np.isinf(vetor).sum()),
                "finitos_fora_regra": int(fora.sum()),
                "minimo_finito": finitos.min(),
                "maximo_finito": finitos.max(),
            }
        )
    return pd.DataFrame(verificacoes)


def conferir_repeticoes(dados, alvo):
    entradas = dados.columns.drop(alvo).tolist()
    # Um perfil usa todas as entradas, sem incluir o alvo nem arredondar valores.
    perfis = dados.groupby(entradas, sort=False, dropna=False)[alvo].agg(
        n_observacoes="size", n_rotulos="nunique"
    )
    rotulos_diferentes = perfis["n_rotulos"].gt(1)
    return {
        "linhas": len(dados),
        "entradas": len(entradas),
        "linhas_identicas_excedentes_xy": int(dados.duplicated(keep="first").sum()),
        "linhas_em_repeticoes_xy": int(dados.duplicated(keep=False).sum()),
        "perfis_distintos_x": len(perfis),
        "perfis_repetidos_x": int(perfis["n_observacoes"].gt(1).sum()),
        "perfis_x_com_rotulos_diferentes": int(rotulos_diferentes.sum()),
        "linhas_em_perfis_com_rotulos_diferentes": int(
            perfis.loc[rotulos_diferentes, "n_observacoes"].sum()
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--saida",
        type=Path,
        default=PROJETO / "results" / "conferencia",
        help="Pasta onde serão gravados o resumo e as regras por coluna.",
    )
    args = parser.parse_args()
    if args.saida.resolve().is_relative_to(PASTA_RAW.resolve()):
        print("Escolha uma pasta de saída fora de data/raw.")
        return 1

    resumos = []
    relatorios = {}
    try:
        for nome, dados, alvo, dominios, inteiras_positivas in carregar_bases():
            if dados.empty:
                raise ValueError(f"A base {nome} não contém observações.")
            valores = conferir_valores(dados, dominios, inteiras_positivas)
            totais = valores[["ausentes", "infinitos", "finitos_fora_regra"]].sum()
            resumo = {"base": nome, **conferir_repeticoes(dados, alvo)}
            resumo.update({chave: int(valor) for chave, valor in totais.items()})
            resumos.append(resumo)
            relatorios[nome] = valores

            print(f"\nBase: {nome}")
            print(f"Observações: {resumo['linhas']} | Entradas: {resumo['entradas']}")
            print(f"Células ausentes: {resumo['ausentes']}")
            print(f"Células com infinito: {resumo['infinitos']}")
            print(f"Valores finitos fora das regras: {resumo['finitos_fora_regra']}")
            print(
                "Linhas idênticas além da primeira (entradas e alvo): "
                f"{resumo['linhas_identicas_excedentes_xy']}"
            )
            print(
                "Todas as linhas envolvidas nessas repetições: "
                f"{resumo['linhas_em_repeticoes_xy']}"
            )
            print(f"Perfis distintos de entradas: {resumo['perfis_distintos_x']}")
            print(f"Perfis de entradas que aparecem mais de uma vez: {resumo['perfis_repetidos_x']}")
            print(
                "Perfis de entradas com rótulos diferentes: "
                f"{resumo['perfis_x_com_rotulos_diferentes']}"
            )
            print(
                "Observações nesses perfis com rótulos diferentes: "
                f"{resumo['linhas_em_perfis_com_rotulos_diferentes']}"
            )

        args.saida.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(resumos).to_csv(args.saida / "resumo.csv", index=False)
        for nome, relatorio in relatorios.items():
            relatorio.to_csv(args.saida / f"{nome}_regras.csv", index=False)
    except (OSError, ValueError) as erro:
        print(f"Não foi possível concluir a conferência: {erro}")
        return 1

    print(f"\nRelatórios salvos em: {args.saida}")
    print("As contagens usam igualdade exata dos valores lidos, sem arredondamento.")
    print("Os arquivos não incluem um identificador individual da pessoa ou da cédula.")
    print("Nenhuma observação foi excluída ou alterada. Nenhum modelo foi treinado.")
    if any(
        resumo["ausentes"] + resumo["infinitos"] + resumo["finitos_fora_regra"] > 0
        for resumo in resumos
    ):
        print("Examine as ocorrências nos relatórios antes de iniciar a modelagem.")
        return 1
    print("Nenhuma violação das regras numéricas verificadas foi encontrada.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

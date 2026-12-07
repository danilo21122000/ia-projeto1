"""Cria e preserva divisões por perfis para as bases CDC e cédulas."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

from conferir_dados import PASTA_RAW, carregar_bases, conferir_valores


PROJETO = Path(__file__).resolve().parents[1]
SEMENTE = 42
N_DOBRAS = 3
FONTES = {
    "cdc": PASTA_RAW / "cdc_diabetes.arff",
    "cedulas": PASTA_RAW / "BankNote_Authentication.csv",
}
ARQUIVOS = ["cdc_indices.csv", "cedulas_indices.csv", "resumo.csv", "metadados.json"]
COLUNAS_INDICES = ["indice_linha", "perfil", "conjunto", "dobra_validacao"]
PROTOCOLO = {
    "semente": SEMENTE,
    "grupo": "igualdade exata de todas as entradas; alvo excluido",
    "reserva_teste": {
        "metodo": "StratifiedGroupKFold",
        "n_splits": 5,
        "shuffle": True,
        "particao_escolhida": 1,
        "criterio": "primeira particao, fixada antes de qualquer modelagem",
    },
    "validacao_no_treino": {
        "metodo": "StratifiedGroupKFold",
        "n_splits": N_DOBRAS,
        "shuffle": True,
    },
    "indices": "posicoes a partir de zero, na ordem original das linhas",
    "dobra_validacao": "0 no teste; 1, 2 ou 3 no treino",
}


def assinatura(arquivo):
    return sha256(arquivo.read_bytes()).hexdigest()


def identificar_perfis(dados, alvo):
    entradas = dados.columns.drop(alvo).tolist()
    # ngroup atribui um identificador a cada combinação, sem arredondar valores.
    return dados.groupby(entradas, sort=False, dropna=False).ngroup().to_numpy(dtype="int64")


def conferir_indices(tabela, y, perfis):
    """Confere cobertura, classes e exclusão de perfis entre conjuntos e dobras."""
    n = len(y)
    if tabela.columns.tolist() != COLUNAS_INDICES or len(tabela) != n:
        raise ValueError("A tabela de índices tem colunas ou tamanho incorretos.")
    for coluna in ["indice_linha", "perfil", "dobra_validacao"]:
        if not pd.api.types.is_integer_dtype(tabela[coluna].dtype):
            raise ValueError(f"A coluna {coluna} dos índices deve conter inteiros.")
    if not np.array_equal(tabela["indice_linha"].to_numpy(), np.arange(n)):
        raise ValueError("Os índices não cobrem todas as linhas na ordem original.")
    if not np.array_equal(tabela["perfil"].to_numpy(), perfis):
        raise ValueError("Os perfis salvos não correspondem às entradas originais.")

    dobras = tabela["dobra_validacao"].to_numpy()
    if set(np.unique(dobras)) != {0, 1, 2, 3}:
        raise ValueError("O teste e as três dobras devem estar presentes.")
    esperado = np.where(dobras == 0, "teste", "treino")
    if not np.array_equal(tabela["conjunto"].to_numpy(), esperado):
        raise ValueError("Há inconsistência entre o conjunto e a dobra de validação.")

    # Um perfil deve ter um único destino: teste (0) ou uma dobra do treino.
    destinos_por_perfil = tabela.groupby("perfil")["dobra_validacao"].nunique()
    if destinos_por_perfil.gt(1).any():
        raise ValueError("Há um perfil compartilhado entre conjuntos ou dobras.")

    treino = dobras > 0
    teste = dobras == 0
    mascaras = [treino, teste]
    for dobra in range(1, N_DOBRAS + 1):
        validacao = dobras == dobra
        ajuste = treino & ~validacao
        mascaras.extend([validacao, ajuste])
    if any(set(np.unique(y[mascara])) != {0, 1} for mascara in mascaras):
        raise ValueError("Falta uma das classes em um conjunto de ajuste ou avaliação.")


def criar_indices(dados, alvo):
    y = dados[alvo].to_numpy()
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("O alvo deve conter as duas classes: 0 e 1.")
    perfis = identificar_perfis(dados, alvo)
    entradas = dados.drop(columns=[alvo])

    # Uma das cinco partes vira o teste (~20%); a escolha é sempre a primeira.
    reserva = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
    treino, teste = next(reserva.split(entradas, y, groups=perfis))

    dobras = np.full(len(dados), -1, dtype="int64")
    dobras[teste] = 0
    validacao = StratifiedGroupKFold(
        n_splits=N_DOBRAS, shuffle=True, random_state=SEMENTE,
    )
    for numero, (_, indices_validacao) in enumerate(
        validacao.split(entradas.iloc[treino], y[treino], groups=perfis[treino]),
        start=1,
    ):
        # Os índices da validação são relativos ao treino; convertemos para o arquivo.
        indices_originais = treino[indices_validacao]
        if (dobras[indices_originais] != -1).any():
            raise ValueError("Uma linha do treino foi atribuída a mais de uma dobra.")
        dobras[indices_originais] = numero

    tabela = pd.DataFrame(
        {
            "indice_linha": np.arange(len(dados), dtype="int64"),
            "perfil": perfis,
            "conjunto": np.where(dobras == 0, "teste", "treino"),
            "dobra_validacao": dobras,
        }
    )
    conferir_indices(tabela, y, perfis)
    return tabela


def resumir(nome, tabela, y):
    dobras = tabela["dobra_validacao"].to_numpy()
    selecoes = [("total", np.ones(len(y), dtype=bool))]
    selecoes.extend([("treino", dobras > 0), ("teste", dobras == 0)])
    selecoes.extend(
        (f"validacao_{dobra}", dobras == dobra)
        for dobra in range(1, N_DOBRAS + 1)
    )
    linhas = []
    for conjunto, mascara in selecoes:
        n = int(mascara.sum())
        n_1 = int((y[mascara] == 1).sum())
        linhas.append(
            {
                "base": nome,
                "conjunto": conjunto,
                "observacoes": n,
                "percentual_base": 100 * n / len(y),
                "perfis": int(tabela.loc[mascara, "perfil"].nunique()),
                "classe_0": n - n_1,
                "classe_1": n_1,
                "percentual_classe_1": 100 * n_1 / n,
            }
        )
    return pd.DataFrame(linhas)


def executar(saida):
    if saida.is_relative_to(PASTA_RAW.resolve()):
        raise ValueError("Escolha uma pasta de saída fora de data/raw.")
    presentes = [nome for nome in ARQUIVOS if (saida / nome).exists()]
    if presentes and len(presentes) != len(ARQUIVOS):
        raise ValueError("A pasta contém uma divisão incompleta; nenhum arquivo será sobrescrito.")
    reusar = bool(presentes)
    metadados = None
    if reusar:
        metadados = json.loads((saida / "metadados.json").read_text(encoding="utf-8"))
        if metadados.get("formato") != 1 or metadados.get("protocolo") != PROTOCOLO:
            raise ValueError("A divisão existente não corresponde ao protocolo atual.")
        for nome in ARQUIVOS[:-1]:
            if assinatura(saida / nome) != metadados["artefatos_sha256"][nome]:
                raise ValueError(f"O arquivo salvo foi alterado: {nome}.")

    assinaturas_originais = {nome: assinatura(caminho) for nome, caminho in FONTES.items()}
    tabelas, resumos, info_bases = {}, [], {}
    for nome, dados, alvo, dominios, inteiras_positivas in carregar_bases():
        verificacoes = conferir_valores(dados, dominios, inteiras_positivas)
        if dados.empty or verificacoes[["ausentes", "infinitos", "finitos_fora_regra"]].to_numpy().any():
            raise ValueError(f"A base {nome} não passou na conferência dos valores.")

        print(f"\nBase: {nome}", flush=True)
        if reusar:
            if assinaturas_originais[nome] != metadados["bases"][nome]["arquivo_sha256"]:
                raise ValueError(f"O arquivo original de {nome} mudou desde a divisão salva.")
            tabela = pd.read_csv(saida / f"{nome}_indices.csv")
            conferir_indices(tabela, dados[alvo].to_numpy(), identificar_perfis(dados, alvo))
            print("Divisão existente conferida e reutilizada.", flush=True)
        else:
            print("Criando reserva de teste e três dobras por perfis...", flush=True)
            tabela = criar_indices(dados, alvo)

        resumo = resumir(nome, tabela, dados[alvo].to_numpy())
        print(resumo.drop(columns="base").to_string(index=False, float_format="%.4f"), flush=True)
        print("Perfis compartilhados entre treino e teste: 0", flush=True)
        print("Perfis compartilhados entre dobras de validação: 0", flush=True)
        print("Todas as linhas preservadas; ambas as classes presentes em cada divisão.", flush=True)
        tabelas[nome] = tabela
        resumos.append(resumo)
        info_bases[nome] = {
            "arquivo": FONTES[nome].relative_to(PROJETO).as_posix(),
            "arquivo_sha256": assinaturas_originais[nome],
            "observacoes": len(dados),
            "perfis": int(tabela["perfil"].nunique()),
            "entradas": dados.columns.drop(alvo).tolist(),
            "tipos": {coluna: str(tipo) for coluna, tipo in dados.dtypes.items()},
            "alvo": alvo,
            "classe_positiva": 1,
        }

    if any(assinatura(FONTES[nome]) != valor for nome, valor in assinaturas_originais.items()):
        raise ValueError("Um arquivo original mudou durante a execução; repita após conferir os dados.")

    if not reusar:
        saida.mkdir(parents=True, exist_ok=True)
        for nome, tabela in tabelas.items():
            tabela.to_csv(saida / f"{nome}_indices.csv", index=False, mode="x")
        pd.concat(resumos, ignore_index=True).to_csv(saida / "resumo.csv", index=False, mode="x")
        metadados = {
            "formato": 1,
            "protocolo": PROTOCOLO,
            "versoes": {
                "python": platform.python_version(), "scikit-learn": sklearn.__version__,
                "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
            },
            "gerador_sha256": assinatura(Path(__file__)),
            "bases": info_bases,
            "artefatos_sha256": {nome: assinatura(saida / nome) for nome in ARQUIVOS[:-1]},
        }
        with (saida / "metadados.json").open("x", encoding="utf-8") as arquivo:
            json.dump(metadados, arquivo, ensure_ascii=False, indent=2)
            arquivo.write("\n")

        # Confere a leitura dos índices efetivamente gravados, além das tabelas em memória.
        for nome, tabela in tabelas.items():
            if not pd.read_csv(saida / f"{nome}_indices.csv").equals(tabela):
                raise ValueError(f"A releitura dos índices de {nome} divergiu da tabela gerada.")

    print(f"\nDivisões {'reutilizadas' if reusar else 'salvas'} em: {saida}")
    print("Índices contam linhas a partir de zero; perfis não são identificadores de pessoas ou cédulas.")
    print("Dobra 0 = teste; dobras 1, 2 e 3 = partes do treino usadas na validação.")
    print("Os arquivos originais foram apenas lidos. Nenhum modelo foi treinado.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--saida", type=Path, default=PROJETO / "results" / "divisoes",
        help="Pasta para os índices, resumo e metadados. Divisões existentes são conferidas e reutilizadas.",
    )
    args = parser.parse_args()
    try:
        executar(args.saida.resolve())
    except (OSError, ValueError, KeyError, TypeError) as erro:
        print(f"Não foi possível preparar as divisões: {erro}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

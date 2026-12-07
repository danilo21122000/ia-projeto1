"""Carrega o treino das divisões preservadas e calcula métricas binárias."""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support,
)

from conferir_dados import carregar_bases, conferir_valores
from preparar_divisoes import (
    ARQUIVOS, FONTES, N_DOBRAS, PROJETO, PROTOCOLO, assinatura,
    conferir_indices, identificar_perfis,
)


PASTA_DIVISOES = PROJETO / "results" / "divisoes"


def separar_treino(dados, alvo, indices):
    """Retorna somente o treino, com índices de CV relativos a esse subconjunto."""
    conferir_indices(indices, dados[alvo].to_numpy(), identificar_perfis(dados, alvo))
    originais = np.flatnonzero(indices["conjunto"].eq("treino").to_numpy())
    treino = dados.iloc[originais].reset_index(drop=True)
    dobras = indices.iloc[originais]["dobra_validacao"].to_numpy()
    # X e y agora começam na posição zero. A CV deve usar essas novas posições.
    cv = [
        (np.flatnonzero(dobras != dobra), np.flatnonzero(dobras == dobra))
        for dobra in range(1, N_DOBRAS + 1)
    ]
    return {
        "X": treino.drop(columns=[alvo]),
        "y": treino[alvo],
        "indices_originais": originais,
        "perfis": indices.iloc[originais]["perfil"].to_numpy(),
        "dobras": dobras,
        "cv": cv,
    }


def carregar_treinos():
    """Valida dados e divisões antes de disponibilizar o treino dos dois estudos."""
    if not all((PASTA_DIVISOES / nome).is_file() for nome in ARQUIVOS):
        raise ValueError("Faltam divisões salvas; execute primeiro preparar_divisoes.py.")
    metadados = json.loads((PASTA_DIVISOES / "metadados.json").read_text(encoding="utf-8"))
    if metadados.get("formato") != 1 or metadados.get("protocolo") != PROTOCOLO:
        raise ValueError("As divisões salvas não correspondem ao protocolo esperado.")
    for nome in ARQUIVOS[:-1]:
        if assinatura(PASTA_DIVISOES / nome) != metadados["artefatos_sha256"][nome]:
            raise ValueError(f"O arquivo de divisão foi alterado: {nome}.")
    for nome, caminho in FONTES.items():
        if assinatura(caminho) != metadados["bases"][nome]["arquivo_sha256"]:
            raise ValueError(f"O arquivo de dados de {nome} mudou após a divisão.")

    treinos = {}
    for nome, dados, alvo, dominios, inteiras_positivas in carregar_bases():
        verificacoes = conferir_valores(dados, dominios, inteiras_positivas)
        if dados.empty or verificacoes[["ausentes", "infinitos", "finitos_fora_regra"]].to_numpy().any():
            raise ValueError(f"A base {nome} não passou na conferência de valores.")
        info = metadados["bases"][nome]
        if alvo != info["alvo"] or dados.columns.drop(alvo).tolist() != info["entradas"]:
            raise ValueError(f"O alvo ou a ordem das entradas de {nome} mudou.")
        indices = pd.read_csv(PASTA_DIVISOES / f"{nome}_indices.csv")
        treinos[nome] = separar_treino(dados, alvo, indices)

    # Não são retornadas entradas ou rótulos de teste para a modelagem desta etapa.
    procedencia = {
        "dados_sha256": {
            nome: info["arquivo_sha256"] for nome, info in metadados["bases"].items()
        },
        "divisoes_sha256": {nome: assinatura(PASTA_DIVISOES / nome) for nome in ARQUIVOS},
    }
    return treinos, procedencia


def avaliar_previsoes(reais, previstas):
    """Métricas por classe e macro, com convenções de denominador zero explícitas."""
    reais, previstas = np.asarray(reais), np.asarray(previstas)
    if reais.ndim != 1 or previstas.ndim != 1 or reais.shape != previstas.shape or reais.size == 0:
        raise ValueError("Rótulos e previsões devem ser vetores não vazios de mesmo tamanho.")
    if not np.isin(reais, [0, 1]).all() or not np.isin(previstas, [0, 1]).all():
        raise ValueError("São permitidos somente os rótulos 0 e 1.")

    matriz = confusion_matrix(reais, previstas, labels=[0, 1])
    vn, fp, fn, vp = (int(valor) for valor in matriz.ravel())
    precisao, revocacao, f1, _ = precision_recall_fscore_support(
        reais, previstas, labels=[0, 1], zero_division=0,
    )
    medidas = {
        "vn": vn, "fp": fp, "fn": fn, "vp": vp,
        "acuracia": float(accuracy_score(reais, previstas)),
        "f1_macro": float(f1_score(reais, previstas, labels=[0, 1], average="macro", zero_division=0)),
    }
    for classe in [0, 1]:
        n_reais = int(matriz[classe, :].sum())
        n_previstas = int(matriz[:, classe].sum())
        medidas.update({
            f"n_reais_{classe}": n_reais,
            f"n_previstas_{classe}": n_previstas,
            f"precisao_{classe}": float(precisao[classe]),
            f"revocacao_{classe}": float(revocacao[classe]),
            f"f1_{classe}": float(f1[classe]),
            f"precisao_{classe}_definida": n_previstas > 0,
            f"revocacao_{classe}_definida": n_reais > 0,
            f"f1_{classe}_definido": n_reais + n_previstas > 0,
        })
    return medidas

"""Avalia a classe majoritária no treino e na validação, preservando o teste."""

import argparse
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier

from conferir_dados import PASTA_RAW
from dados_experimento import PASTA_DIVISOES, avaliar_previsoes, carregar_treinos
from preparar_divisoes import PROJETO, assinatura


METRICAS = [
    "acuracia", "precisao_0", "revocacao_0", "f1_0",
    "precisao_1", "revocacao_1", "f1_1", "f1_macro",
]


def avaliar_base(nome, treino):
    X, y = treino["X"], treino["y"]
    registros = []
    previsoes_validacao = np.full(len(y), -1, dtype="int64")
    cobertura = np.zeros(len(y), dtype="int64")
    for rodada, (ajuste, validacao) in enumerate(treino["cv"], start=1):
        modelo = DummyClassifier(strategy="most_frequent")
        modelo.fit(X.iloc[ajuste], y.iloc[ajuste])
        previstas = modelo.predict(X.iloc[validacao])
        previsoes_validacao[validacao] = previstas
        cobertura[validacao] += 1
        registros.append({
            "base": nome, "avaliacao": f"validacao_{rodada}",
            "n_ajuste": len(ajuste), "n_avaliacao": len(validacao),
            "classe_prevista": int(modelo.classes_[np.argmax(modelo.class_prior_)]),
            **avaliar_previsoes(y.iloc[validacao], previstas),
        })
    if not np.all(cobertura == 1):
        raise ValueError("Cada linha do treino deve ser validada exatamente uma vez.")

    modelo = DummyClassifier(strategy="most_frequent")
    modelo.fit(X, y)
    previsoes_treino = modelo.predict(X)
    registros.append({
        "base": nome, "avaliacao": "treino_completo",
        "n_ajuste": len(y), "n_avaliacao": len(y),
        "classe_prevista": int(modelo.classes_[np.argmax(modelo.class_prior_)]),
        **avaliar_previsoes(y, previsoes_treino),
    })
    metricas = pd.DataFrame(registros)
    # A média usada na comparação é a média dos três escores, sem juntar as dobras.
    media = metricas.iloc[:3][METRICAS].mean()
    resumo = {"base": nome, "dobras": 3, **media.to_dict()}
    previsoes = pd.DataFrame({
        "indice_linha": treino["indices_originais"],
        "dobra_validacao": treino["dobras"],
        "classe_real": y.to_numpy(),
        "previsao_validacao": previsoes_validacao,
        "previsao_treino_completo": previsoes_treino,
    })
    return metricas, resumo, previsoes


def executar(saida):
    for protegida in [PASTA_RAW.resolve(), PASTA_DIVISOES.resolve()]:
        if saida.is_relative_to(protegida):
            raise ValueError("A saída deve ficar fora dos dados originais e das divisões.")
    treinos, procedencia = carregar_treinos()
    arquivos, metricas_todas, resumos = {}, [], []
    for nome, treino in treinos.items():
        metricas, resumo, previsoes = avaliar_base(nome, treino)
        metricas_todas.append(metricas)
        resumos.append(resumo)
        arquivos[f"previsoes_{nome}.csv"] = previsoes

        print(f"\nBase: {nome}", flush=True)
        print("Referência: DummyClassifier(strategy='most_frequent').")
        print("A classe mais frequente é aprendida somente no respectivo ajuste.")
        colunas = ["avaliacao", "n_ajuste", "n_avaliacao", "classe_prevista", "vn", "fp", "fn", "vp"]
        print(metricas[colunas].to_string(index=False))
        comparacao = metricas[["avaliacao", *METRICAS]].copy()
        comparacao.loc[len(comparacao)] = ["media_validacao", *[resumo[m] for m in METRICAS]]
        print("\nMétricas por classe e F1 macro:")
        print(comparacao.to_string(index=False, float_format="%.4f"))
        print("VN, FP, FN e VP: classe positiva 1; matriz com linhas reais e colunas previstas.")
        for classe in [0, 1]:
            if not metricas[f"precisao_{classe}_definida"].all():
                print(f"Precisão da classe {classe} indefinida quando não prevista: registrada como 0 (zero_division=0).")

    arquivos["metricas.csv"] = pd.concat(metricas_todas, ignore_index=True)
    arquivos["resumo_validacao.csv"] = pd.DataFrame(resumos)
    saida.mkdir(parents=True, exist_ok=True)
    for nome, tabela in arquivos.items():
        tabela.to_csv(saida / nome, index=False)
    metadados = {
        "formato": 1,
        "metodo": {"classe": "DummyClassifier", "strategy": "most_frequent"},
        "classe_positiva": 1,
        "zero_division": 0,
        "indicadores_definicao": "Colunas *_definida e *_definido indicam denominador positivo.",
        "media_validacao": "media aritmetica das tres rodadas, com o mesmo peso por rodada",
        "avaliacao_teste_realizada": False,
        "previsoes": "somente linhas do treino; validacao fora do respectivo ajuste",
        "versoes": {
            "python": platform.python_version(), "scikit-learn": sklearn.__version__,
            "numpy": np.__version__, "pandas": pd.__version__,
        },
        **procedencia,
        "codigo_sha256": {
            nome: assinatura(PROJETO / "scripts" / nome)
            for nome in ["avaliar_referencia.py", "dados_experimento.py", "conferir_dados.py", "preparar_divisoes.py"]
        },
        "artefatos_sha256": {nome: assinatura(saida / nome) for nome in arquivos},
    }
    (saida / "metadados_referencia.json").write_text(
        json.dumps(metadados, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(f"\nResultados salvos em: {saida}")
    print("As previsões salvas abrangem somente o treino e suas dobras de validação.")
    print("Nenhuma previsão ou métrica de teste foi calculada. As divisões foram apenas lidas.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--saida", type=Path, default=PROJETO / "results" / "referencia",
        help="Pasta dos resultados da referência; uma nova execução atualiza esses arquivos.",
    )
    args = parser.parse_args()
    try:
        executar(args.saida.resolve())
    except (OSError, ValueError, KeyError, TypeError) as erro:
        print(f"Não foi possível avaliar a referência: {erro}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

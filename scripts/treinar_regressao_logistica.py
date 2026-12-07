"""Seleciona C da regressão logística por validação, sem avaliar o teste reservado."""

import argparse
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
import warnings

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from threadpoolctl import threadpool_limits

from conferir_dados import PASTA_RAW
from dados_experimento import PASTA_DIVISOES, avaliar_previsoes, carregar_treinos
from preparar_divisoes import PROJETO, assinatura


VALORES_C = [0.1, 1.0, 10.0]
MAX_ITER = 2000
TOL = 1e-6
METRICAS = [
    "acuracia", "precisao_0", "revocacao_0", "f1_0",
    "precisao_1", "revocacao_1", "f1_1", "f1_macro",
]


def pontuar(modelo, X, y):
    """Registra métricas e contagens tanto na validação quanto no ajuste da dobra."""
    return avaliar_previsoes(y, modelo.predict(X))


def criar_busca(nome, cv, verbose=2):
    pipeline = Pipeline([
        ("escala", StandardScaler()),
        ("classificador", LogisticRegression(
            solver="lbfgs", l1_ratio=0.0,
            class_weight="balanced" if nome == "cdc" else None,
            max_iter=MAX_ITER, tol=TOL,
        )),
    ])
    return GridSearchCV(
        pipeline, {"classificador__C": VALORES_C},
        scoring=pontuar, refit="f1_macro", cv=cv,
        n_jobs=1, return_train_score=True, error_score="raise", verbose=verbose,
    )


def ajustar_busca(nome, treino, verbose=2):
    busca = criar_busca(nome, treino["cv"], verbose)
    inicio = perf_counter()
    # Execução sequencial e uma thread numérica tornam os ajustes acompanháveis.
    # Uma falta de convergência interrompe a busca, em vez de validar o ajuste.
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        busca.fit(treino["X"], treino["y"])
    return busca, perf_counter() - inicio


def pesos_classes(nome, y):
    if nome == "cdc":
        return compute_class_weight("balanced", classes=np.array([0, 1]), y=np.asarray(y))
    return np.array([1.0, 1.0])


def organizar_busca(nome, busca, treino):
    resultados = busca.cv_results_
    campos = list(avaliar_previsoes([0, 1], [0, 1]))
    resumo, dobras = [], []
    for candidato, parametros in enumerate(resultados["params"]):
        c = float(parametros["classificador__C"])
        linha = {"base": nome, "C": c, "posicao_f1_macro": int(resultados["rank_test_f1_macro"][candidato])}
        for rodada in range(3):
            linha[f"f1_macro_dobra_{rodada + 1}"] = resultados[f"split{rodada}_test_f1_macro"][candidato]
        for campo in METRICAS:
            # "test" em cv_results_ significa a validação da dobra, não a reserva.
            linha[f"media_validacao_{campo}"] = resultados[f"mean_test_{campo}"][candidato]
            linha[f"media_ajuste_dobras_{campo}"] = resultados[f"mean_train_{campo}"][candidato]
        linha["desvio_padrao_validacao_f1_macro"] = resultados["std_test_f1_macro"][candidato]
        linha["tempo_medio_ajuste_segundos"] = resultados["mean_fit_time"][candidato]
        linha["tempo_medio_avaliacao_segundos"] = resultados["mean_score_time"][candidato]
        resumo.append(linha)

        for rodada, (ajuste, validacao) in enumerate(treino["cv"]):
            peso_0, peso_1 = pesos_classes(nome, treino["y"].iloc[ajuste])
            for etapa, chave, indices in [("validacao", "test", validacao), ("ajuste_dobra", "train", ajuste)]:
                medidas = {}
                for campo in campos:
                    valor = resultados[f"split{rodada}_{chave}_{campo}"][candidato]
                    if campo.endswith(("_definida", "_definido")):
                        medidas[campo] = bool(valor)
                    elif campo in METRICAS:
                        medidas[campo] = float(valor)
                    else:
                        medidas[campo] = int(valor)
                dobras.append({
                    "base": nome, "C": c, "rodada": rodada + 1, "avaliacao": etapa,
                    "n_ajuste": len(ajuste), "n_avaliacao": len(indices),
                    "peso_classe_0_no_ajuste": float(peso_0),
                    "peso_classe_1_no_ajuste": float(peso_1), **medidas,
                })
    return pd.DataFrame(resumo), pd.DataFrame(dobras)


def carregar_referencia(procedencia):
    pasta = PROJETO / "results" / "referencia"
    meta = json.loads((pasta / "metadados_referencia.json").read_text(encoding="utf-8"))
    for campo in ["dados_sha256", "divisoes_sha256"]:
        if meta[campo] != procedencia[campo]:
            raise ValueError("A referência foi produzida com dados ou divisões diferentes.")
    if meta.get("metodo") != {"classe": "DummyClassifier", "strategy": "most_frequent"}:
        raise ValueError("O método salvo não é a referência da classe majoritária.")
    for nome, valor in meta["artefatos_sha256"].items():
        if assinatura(pasta / nome) != valor:
            raise ValueError(f"Um resultado da referência foi alterado: {nome}.")
    tabela = pd.read_csv(pasta / "resumo_validacao.csv").set_index("base")
    if set(tabela.index) != {"cdc", "cedulas"} or len(tabela) != 2 or not tabela["dobras"].eq(3).all():
        raise ValueError("O resumo da referência deve conter as duas bases e três dobras.")
    return tabela, assinatura(pasta / "metadados_referencia.json")


def executar(saida):
    for protegida in [PASTA_RAW.resolve(), PASTA_DIVISOES.resolve(), (PROJETO / "results" / "referencia").resolve()]:
        if saida.is_relative_to(protegida):
            raise ValueError("Escolha uma saída fora dos dados, divisões e referência.")
    if saida.exists() and (not saida.is_dir() or any(saida.iterdir())):
        raise ValueError("A saída deve ser uma pasta nova ou vazia; resultados existentes serão preservados. Use --saida para outro destino.")

    print("Conferindo dados, perfis, divisões e referência...", flush=True)
    treinos, procedencia = carregar_treinos()
    referencia, referencia_sha = carregar_referencia(procedencia)
    arquivos, modelos, info_bases, coeficientes, metricas_treino, resumos = {}, {}, {}, [], [], []
    for nome, treino in treinos.items():
        X, y = treino["X"], treino["y"]
        print(f"\nBase: {nome} | treino: {len(y)} | entradas: {X.shape[1]}", flush=True)
        print("C = 0.1, 1 e 10; três dobras salvas; nove ajustes e um reajuste no treino completo.", flush=True)
        print(f"Pesos de classes: {'balanced' if nome == 'cdc' else 'uniformes'}; uma thread numérica.", flush=True)
        busca, duracao = ajustar_busca(nome, treino)
        tabela, dobras = organizar_busca(nome, busca, treino)
        arquivos[f"busca_{nome}.csv"], arquivos[f"dobras_{nome}.csv"] = tabela, dobras
        melhor = busca.best_estimator_
        modelos[nome] = melhor
        classificador, escala = melhor.named_steps["classificador"], melhor.named_steps["escala"]
        np.testing.assert_array_equal(classificador.classes_, [0, 1])
        if int(escala.n_samples_seen_) != len(y):
            raise ValueError("O padronizador final não foi ajustado no treino completo.")
        with threadpool_limits(limits=1):
            previstas = melhor.predict(X)
            probabilidades = melhor.predict_proba(X)[:, 1]
        medidas = avaliar_previsoes(y, previstas)
        c = float(busca.best_params_["classificador__C"])
        metricas_treino.append({"base": nome, "C": c, "avaliacao": "treino_completo", "observacoes": len(y), **medidas})
        arquivos[f"previsoes_treino_{nome}.csv"] = pd.DataFrame({
            "indice_linha": treino["indices_originais"], "classe_real": y.to_numpy(),
            "classe_prevista": previstas, "probabilidade_modelo_classe_1": probabilidades,
        })
        for posicao, coluna in enumerate(X.columns):
            coeficientes.append({
                "base": nome, "entrada": coluna,
                "coeficiente_padronizado": float(classificador.coef_[0, posicao]),
                "media_treino": float(escala.mean_[posicao]),
                "escala_treino": float(escala.scale_[posicao]),
                "variancia_escala_ddof_0": float(escala.var_[posicao]),
            })
        peso_0, peso_1 = pesos_classes(nome, y)
        indice = int(busca.best_index_)
        resumos.append({
            "base": nome, "C_selecionado": c,
            "f1_macro_validacao": float(busca.best_score_),
            "desvio_padrao_validacao_ddof_0": float(busca.cv_results_["std_test_f1_macro"][indice]),
            "f1_macro_referencia_validacao": float(referencia.loc[nome, "f1_macro"]),
            "f1_macro_treino_completo": medidas["f1_macro"],
            "acuracia_treino_completo": medidas["acuracia"],
            "tempo_busca_e_reajuste_segundos": duracao,
        })
        info_bases[nome] = {
            "treino_observacoes": len(y), "entradas": X.columns.tolist(),
            "C_selecionado": c, "indice_melhor_configuracao": indice,
            "parametros_classificador": classificador.get_params(deep=False),
            "classes": classificador.classes_.tolist(),
            "intercepto_padronizado": classificador.intercept_.tolist(),
            "iteracoes_reajuste": classificador.n_iter_.tolist(),
            "peso_classe_0_reajuste": float(peso_0), "peso_classe_1_reajuste": float(peso_1),
        }
        print("\nF1 macro na validação (valores completos usados na seleção):")
        colunas = ["C", "f1_macro_dobra_1", "f1_macro_dobra_2", "f1_macro_dobra_3", "media_validacao_f1_macro", "desvio_padrao_validacao_f1_macro"]
        print(tabela[colunas].to_string(index=False, float_format="%.6f"), flush=True)
        print(f"C selecionado: {c:g} | F1 macro médio: {busca.best_score_:.6f}")
        print(f"F1 macro médio da referência: {referencia.loc[nome, 'f1_macro']:.6f}")
        print("\nMétricas no treino completo (dados usados no reajuste):")
        print(pd.DataFrame([{campo: medidas[campo] for campo in METRICAS}]).to_string(index=False, float_format="%.6f"))
        print(f"Matriz de treino: [[{medidas['vn']}, {medidas['fp']}], [{medidas['fn']}, {medidas['vp']}]]; linhas reais, colunas previstas, ordem 0 e 1.")
        print(f"Pesos de classes no reajuste: classe 0 = {peso_0:.6f}; classe 1 = {peso_1:.6f}.")
        print(f"Tempo da busca e reajuste: {duracao:.2f} segundos.", flush=True)

    arquivos["coeficientes.csv"] = pd.DataFrame(coeficientes)
    arquivos["metricas_treino.csv"] = pd.DataFrame(metricas_treino)
    arquivos["resumo.csv"] = pd.DataFrame(resumos)
    saida.mkdir(parents=True, exist_ok=True)
    for nome, tabela in arquivos.items():
        tabela.to_csv(saida / nome, index=False, mode="x")
    for nome, modelo in modelos.items():
        caminho = saida / f"modelo_{nome}.joblib"
        joblib.dump(modelo, caminho)
    nomes_artefatos = [*arquivos, *[f"modelo_{nome}.joblib" for nome in modelos]]
    metadados = {
        "formato": 1, "metodo": "StandardScaler + LogisticRegression",
        "valores_C": VALORES_C, "dobras": 3, "selecao": "maior media de F1 macro na validacao",
        "desempate": "primeira configuracao em empate exato; ordem C=0.1, 1, 10",
        "classe_positiva": 1, "zero_division": 0, "processos_busca": 1, "threads_numericas": 1,
        "padronizacao": "aprendida em cada ajuste de dobra; reajustada no treino completo apos selecao",
        "avaliacao_teste_realizada": False,
        "metricas": "sem ponderacao na avaliacao; pesos de classes aplicados somente na perda de treinamento",
        "desvio_padrao_validacao": "descritivo entre tres escores, ddof=0; nao e intervalo de confianca",
        "previsoes_salvas": "somente treino completo; nao sao previsoes fora da amostra",
        "bases": info_bases, **procedencia, "referencia_metadados_sha256": referencia_sha,
        "versoes": {
            "python": platform.python_version(), "scikit-learn": sklearn.__version__,
            "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
            "joblib": joblib.__version__,
        },
        "codigo_sha256": {
            nome: assinatura(PROJETO / "scripts" / nome)
            for nome in ["treinar_regressao_logistica.py", "dados_experimento.py", "conferir_dados.py", "preparar_divisoes.py"]
        },
        "artefatos_sha256": {nome: assinatura(saida / nome) for nome in nomes_artefatos},
    }
    with (saida / "metadados.json").open("x", encoding="utf-8") as arquivo:
        json.dump(metadados, arquivo, ensure_ascii=False, indent=2)
        arquivo.write("\n")
    print(f"\nResultados e modelos salvos em: {saida}")
    print("Nenhuma previsão ou métrica do teste reservado foi calculada.")
    print("Convergência verificada pela ausência de ConvergenceWarning nos ajustes; dados e divisões apenas lidos.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saida", type=Path, default=PROJETO / "results" / "regressao_logistica", help="Pasta nova ou vazia para resultados e modelos.")
    args = parser.parse_args()
    try:
        executar(args.saida.resolve())
    except (OSError, ValueError, KeyError, TypeError, ConvergenceWarning) as erro:
        print(f"Não foi possível concluir a regressão logística: {erro}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

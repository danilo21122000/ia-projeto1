"""Seleciona k por validação cruzada e reajusta KNN sem avaliar o teste reservado."""

import argparse
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

import joblib
from joblib import parallel_config
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn import config_context
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from dados_experimento import PASTA_DIVISOES, avaliar_previsoes, carregar_treinos
from preparar_divisoes import PROJETO, assinatura
from treinar_regressao_logistica import METRICAS, carregar_referencia


VALORES_K = [5, 15, 31]
LOTE_CONSULTAS = 512
MEMORIA_TRABALHO_MIB = 128
FONTES = [
    "treinar_knn.py", "treinar_regressao_logistica.py", "dados_experimento.py",
    "conferir_dados.py", "preparar_divisoes.py",
]


def criar_pipeline():
    return Pipeline([
        ("escala", StandardScaler()),
        ("classificador", KNeighborsClassifier(
            weights="uniform", metric="euclidean", algorithm="brute", n_jobs=1,
        )),
    ])


def prever_em_lotes(modelo, X, tamanho_lote=LOTE_CONSULTAS, progresso=False):
    """Consulta todas as linhas em lotes, conservando a ordem e o ajuste completo."""
    if tamanho_lote < 1 or len(X) == 0:
        raise ValueError("A consulta deve ter linhas e um tamanho de lote positivo.")
    previstas = []
    with threadpool_limits(limits=1), config_context(working_memory=MEMORIA_TRABALHO_MIB):
        for numero, inicio in enumerate(range(0, len(X), tamanho_lote), start=1):
            fim = min(inicio + tamanho_lote, len(X))
            lote = X.iloc[inicio:fim] if hasattr(X, "iloc") else X[inicio:fim]
            # X é passado explicitamente: no próprio treino, pode ser seu próprio vizinho.
            previstas.append(modelo.predict(lote))
            if progresso and (numero % 50 == 0 or fim == len(X)):
                print(f"  Previsões de treino: {fim} de {len(X)}.", flush=True)
    return np.concatenate(previstas)


def pontuar(modelo, X, y):
    inicio = perf_counter()
    medidas = avaliar_previsoes(y, prever_em_lotes(modelo, X))
    medidas["tempo_avaliacao_segundos"] = perf_counter() - inicio
    return medidas


def ajustar_busca(treino, processos, verbose=2):
    if min(len(ajuste) for ajuste, _ in treino["cv"]) < max(VALORES_K):
        raise ValueError("Há menos observações no ajuste de uma dobra que o maior k.")
    busca = GridSearchCV(
        criar_pipeline(), {"classificador__n_neighbors": VALORES_K},
        scoring=pontuar, refit=False, cv=treino["cv"], n_jobs=processos,
        pre_dispatch=processos, return_train_score=True, error_score="raise", verbose=verbose,
    )
    inicio = perf_counter()
    with threadpool_limits(limits=1), parallel_config(backend="loky", inner_max_num_threads=1):
        busca.fit(treino["X"], treino["y"])
    return busca.cv_results_, perf_counter() - inicio


def escolher_indice(resultados):
    escores = np.asarray(resultados["mean_test_f1_macro"], dtype=float)
    if escores.size == 0 or not np.isfinite(escores).all():
        raise ValueError("A busca contém escores ausentes ou não finitos.")
    return int(np.argmax(escores))


def organizar_busca(nome, resultados, treino):
    campos = [*avaliar_previsoes([0, 1], [0, 1]), "tempo_avaliacao_segundos"]
    resumo, dobras = [], []
    for candidato, parametros in enumerate(resultados["params"]):
        k = int(parametros["classificador__n_neighbors"])
        linha = {"base": nome, "k": k, "posicao_f1_macro": int(resultados["rank_test_f1_macro"][candidato])}
        for rodada in range(3):
            linha[f"f1_macro_dobra_{rodada + 1}"] = resultados[f"split{rodada}_test_f1_macro"][candidato]
        for campo in METRICAS:
            linha[f"media_validacao_{campo}"] = resultados[f"mean_test_{campo}"][candidato]
            linha[f"media_ajuste_dobras_{campo}"] = resultados[f"mean_train_{campo}"][candidato]
        linha["desvio_padrao_validacao_f1_macro"] = resultados["std_test_f1_macro"][candidato]
        linha["tempo_medio_ajuste_segundos"] = resultados["mean_fit_time"][candidato]
        linha["tempo_medio_avaliacao_validacao_segundos"] = resultados["mean_test_tempo_avaliacao_segundos"][candidato]
        linha["tempo_medio_avaliacao_ajuste_segundos"] = resultados["mean_train_tempo_avaliacao_segundos"][candidato]
        resumo.append(linha)
        for rodada, (ajuste, validacao) in enumerate(treino["cv"]):
            for etapa, chave, indices in [("validacao", "test", validacao), ("ajuste_dobra", "train", ajuste)]:
                medidas = {}
                for campo in campos:
                    valor = resultados[f"split{rodada}_{chave}_{campo}"][candidato]
                    if campo.endswith(("_definida", "_definido")):
                        medidas[campo] = bool(valor)
                    elif campo in METRICAS or campo == "tempo_avaliacao_segundos":
                        medidas[campo] = float(valor)
                    else:
                        medidas[campo] = int(valor)
                dobras.append({"base": nome, "k": k, "rodada": rodada + 1,
                               "avaliacao": etapa, "n_ajuste": len(ajuste),
                               "n_avaliacao": len(indices), **medidas})
    return pd.DataFrame(resumo), pd.DataFrame(dobras)


def escrever_json(caminho, valor):
    with caminho.open("x", encoding="utf-8") as arquivo:
        json.dump(valor, arquivo, ensure_ascii=False, indent=2)
        arquivo.write("\n")


def salvar_objeto(caminho, objeto):
    with caminho.open("xb") as arquivo:
        joblib.dump(objeto, arquivo)


def hashes(saida, nomes):
    return {nome: assinatura(saida / nome) for nome in nomes}


def ler_etapa(saida, nome, contexto, vinculos=None):
    meta = json.loads((saida / nome).read_text(encoding="utf-8"))
    if meta.get("contexto") != contexto or meta.get("vinculos", {}) != (vinculos or {}):
        raise ValueError(f"{nome} pertence a outro código, protocolo ou execução. Preserve a pasta e use --saida para outro destino.")
    for arquivo, esperado in meta["artefatos_sha256"].items():
        if assinatura(saida / arquivo) != esperado:
            raise ValueError(f"O artefato {arquivo} foi alterado ou está incompleto.")
    return meta


def conferir_modelo(modelo, treino, parametros):
    escala, knn = modelo.named_steps["escala"], modelo.named_steps["classificador"]
    np.testing.assert_array_equal(knn.classes_, [0, 1])
    if int(escala.n_samples_seen_) != len(treino["y"]) or knn.n_samples_fit_ != len(treino["y"]):
        raise ValueError("O modelo salvo não corresponde a todas as linhas do treino.")
    if knn.n_features_in_ != treino["X"].shape[1] or modelo.feature_names_in_.tolist() != treino["X"].columns.tolist():
        raise ValueError("As entradas do modelo não correspondem ao treino.")
    if any(modelo.get_params()[chave] != valor for chave, valor in parametros.items()):
        raise ValueError("Os parâmetros do modelo não correspondem à seleção salva.")
    if knn.algorithm != "brute" or knn.weights != "uniform" or knn.effective_metric_ != "euclidean" or knn.n_jobs != 1:
        raise ValueError("O modelo não corresponde à busca exata e à votação uniforme previstas.")


def ajustar_final(treino, parametros):
    modelo = criar_pipeline().set_params(**parametros)
    inicio = perf_counter()
    with threadpool_limits(limits=1):
        modelo.fit(treino["X"], treino["y"])
    conferir_modelo(modelo, treino, parametros)
    return modelo, perf_counter() - inicio


def salvar_finais(saida, contexto, vinculos, modelo, treino, resultados, meta_busca, meta_modelo, referencia):
    arquivos = ["previsoes_treino.csv", "metricas_treino.csv", "resumo.csv"]
    if any((saida / nome).exists() for nome in arquivos):
        raise ValueError("Há arquivos finais sem manifesto de conclusão. Preserve-os para conferência antes de retomar.")
    print("Calculando previsões e métricas no próprio treino completo...", flush=True)
    inicio = perf_counter()
    previstas = prever_em_lotes(modelo, treino["X"], progresso=True)
    medidas = avaliar_previsoes(treino["y"], previstas)
    duracao = perf_counter() - inicio
    indice = escolher_indice(resultados)
    k = int(resultados["params"][indice]["classificador__n_neighbors"])
    pd.DataFrame({"indice_linha": treino["indices_originais"], "perfil": treino["perfis"],
                  "classe_real": treino["y"].to_numpy(), "classe_prevista": previstas}).to_csv(
                      saida / "previsoes_treino.csv", index=False, mode="x")
    pd.DataFrame([{"base": contexto["base"], "k": k, "avaliacao": "treino_completo",
                   "observacoes": len(previstas), **medidas}]).to_csv(saida / "metricas_treino.csv", index=False, mode="x")
    resumo = {
        "base": contexto["base"], "k_selecionado": k,
        "f1_macro_validacao": float(resultados["mean_test_f1_macro"][indice]),
        "desvio_padrao_validacao_ddof_0": float(resultados["std_test_f1_macro"][indice]),
        "f1_macro_referencia_validacao": float(referencia.loc[contexto["base"], "f1_macro"]),
        "f1_macro_treino_completo": medidas["f1_macro"], "acuracia_treino_completo": medidas["acuracia"],
        "tempo_busca_cv_segundos": meta_busca["tempo_busca_cv_segundos"],
        "tempo_reajuste_segundos": meta_modelo["tempo_reajuste_segundos"],
        "tempo_previsoes_metricas_treino_segundos": duracao,
    }
    pd.DataFrame([resumo]).to_csv(saida / "resumo.csv", index=False, mode="x")
    escrever_json(saida / "metadados.json", {
        "contexto": contexto, "vinculos": vinculos, "concluido": True,
        "avaliacao_teste_realizada": False, "classe_positiva": 1, "zero_division": 0,
        "selecao": "maior media de F1 macro de validacao; menor k no empate exato",
        "desvio_padrao_validacao": "ddof=0; descritivo, nao e intervalo de confianca",
        "previsoes_salvas": "somente treino completo; proprio ponto pode participar como vizinho",
        "artefatos_sha256": hashes(saida, arquivos),
    })


def executar(nome, processos, saida, verbose=2):
    protegidas = [(PROJETO / "data").resolve(), PASTA_DIVISOES.resolve()]
    protegidas += [(PROJETO / "results" / pasta).resolve() for pasta in [
        "referencia", "regressao_logistica", "piloto_svm", "svm_linear", "svm_rbf",
    ]]
    if any(saida.is_relative_to(pasta) for pasta in protegidas) or saida == (PROJETO / "results").resolve():
        raise ValueError("Escolha uma saída exclusiva para KNN, fora dos dados e resultados anteriores.")
    print("Conferindo dados, perfis, divisões e referência...", flush=True)
    treinos, procedencia = carregar_treinos()
    treino = treinos[nome]
    referencia, referencia_sha = carregar_referencia(procedencia)
    contexto = {
        "formato": 1, "base": nome, "metodo": "KNeighborsClassifier",
        "grade": {"classificador__n_neighbors": VALORES_K}, "dobras": 3,
        "processos_busca": processos, "threads_numericas_por_processo": 1,
        "algoritmo": "brute", "metrica": "euclidean", "votacao": "uniform",
        "lote_consultas": LOTE_CONSULTAS, "memoria_trabalho_sklearn_MiB": MEMORIA_TRABALHO_MIB,
        "ordem_dados": "ordem original preservada dentro de cada ajuste",
        "empates_distancia": "tratamento nativo do sklearn; podem depender da ordem dos dados",
        "avaliacao_teste_realizada": False, **procedencia,
        "referencia_metadados_sha256": referencia_sha,
        "codigo_sha256": {arquivo: assinatura(PROJETO / "scripts" / arquivo) for arquivo in FONTES},
        "versoes": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "joblib": joblib.__version__},
    }
    print(f"\nBase: {nome} | treino: {len(treino['y'])} | entradas: {treino['X'].shape[1]}", flush=True)
    print(f"k = {VALORES_K} | três dobras salvas | até {processos} processos.", flush=True)
    print("Distância euclidiana, votos uniformes, busca exata; StandardScaler dentro do Pipeline.", flush=True)
    print(f"Consultas em lotes de até {LOTE_CONSULTAS}; todas as linhas do ajuste disponíveis como vizinhas.", flush=True)
    busca_meta = saida / "metadados_busca.json"
    if busca_meta.exists():
        meta_busca = ler_etapa(saida, busca_meta.name, contexto)
        resultados = joblib.load(saida / "resultados_cv.joblib")
        print("Busca completa já salva e conferida; reutilizando sem repetir as rodadas.", flush=True)
    else:
        if saida.exists() and (not saida.is_dir() or any(saida.iterdir())):
            raise ValueError("A pasta contém arquivos sem uma busca válida concluída. Preserve-os e use --saida para outro destino.")
        resultados, duracao = ajustar_busca(treino, processos, verbose)
        indice = escolher_indice(resultados)
        tabela, dobras = organizar_busca(nome, resultados, treino)
        saida.mkdir(parents=True, exist_ok=True)
        tabela.to_csv(saida / "busca.csv", index=False, mode="x")
        dobras.to_csv(saida / "dobras.csv", index=False, mode="x")
        salvar_objeto(saida / "resultados_cv.joblib", resultados)
        meta_busca = {"contexto": contexto, "indice_selecionado": indice,
                      "parametros_selecionados": resultados["params"][indice],
                      "tempo_busca_cv_segundos": duracao,
                      "artefatos_sha256": hashes(saida, ["busca.csv", "dobras.csv", "resultados_cv.joblib"])}
        escrever_json(busca_meta, meta_busca)
        print("Busca completa salva antes do reajuste no treino completo.", flush=True)
    indice = escolher_indice(resultados)
    parametros = resultados["params"][indice]
    if indice != meta_busca["indice_selecionado"] or parametros != meta_busca["parametros_selecionados"]:
        raise ValueError("A seleção salva não corresponde aos escores da busca.")
    print("\nF1 macro na validação:")
    colunas = ["k", "f1_macro_dobra_1", "f1_macro_dobra_2", "f1_macro_dobra_3", "media_validacao_f1_macro", "desvio_padrao_validacao_f1_macro"]
    print(pd.read_csv(saida / "busca.csv")[colunas].to_string(index=False, float_format="%.6f"), flush=True)
    print(f"k selecionado: {parametros['classificador__n_neighbors']}", flush=True)
    modelo_meta = saida / "metadados_modelo.json"
    vinculo_busca = {"metadados_busca_sha256": assinatura(busca_meta)}
    if modelo_meta.exists():
        meta_modelo = ler_etapa(saida, modelo_meta.name, contexto, vinculo_busca)
    else:
        if (saida / "modelo.joblib").exists():
            raise ValueError("Há um modelo sem manifesto válido. Preserve-o para conferência antes de retomar.")
        print(f"Iniciando um novo fit em todo o treino: {len(treino['y'])} observações.", flush=True)
        modelo, duracao = ajustar_final(treino, parametros)
        salvar_objeto(saida / "modelo.joblib", modelo)
        knn, escala = modelo.named_steps["classificador"], modelo.named_steps["escala"]
        meta_modelo = {
            "contexto": contexto, "vinculos": vinculo_busca,
            "tempo_reajuste_segundos": duracao, "observacoes_reajuste": knn.n_samples_fit_,
            "entradas": treino["X"].columns.tolist(), "parametros_classificador": knn.get_params(deep=False),
            "classes": knn.classes_.tolist(), "metrica_efetiva": knn.effective_metric_,
            "escala": {"n_observacoes": int(escala.n_samples_seen_), "media": escala.mean_.tolist(), "variancia_ddof_0": escala.var_.tolist(), "escala": escala.scale_.tolist()},
            "artefatos_sha256": hashes(saida, ["modelo.joblib"]),
        }
        escrever_json(modelo_meta, meta_modelo)
        print(f"Modelo reajustado salvo. Tempo: {duracao:.3f} s.", flush=True)
    vinculos = {**vinculo_busca, "metadados_modelo_sha256": assinatura(modelo_meta)}
    if (saida / "metadados.json").exists():
        ler_etapa(saida, "metadados.json", contexto, vinculos)
        print("Avaliação de treino já concluída e conferida; reutilizando os arquivos.", flush=True)
    else:
        modelo = joblib.load(saida / "modelo.joblib")
        conferir_modelo(modelo, treino, parametros)
        salvar_finais(saida, contexto, vinculos, modelo, treino, resultados, meta_busca, meta_modelo, referencia)
    print("\nResultado final da seleção e do reajuste:")
    resumo = pd.read_csv(saida / "resumo.csv")
    print(resumo[["base", "k_selecionado", "f1_macro_validacao", "desvio_padrao_validacao_ddof_0"]].to_string(index=False, float_format="%.6f"), flush=True)
    print(f"F1 macro médio da referência: {resumo.iloc[0]['f1_macro_referencia_validacao']:.6f}.")
    print(f"Observações usadas para aprender a escala e registrar os vizinhos: {meta_modelo['observacoes_reajuste']}.")
    for campo in ["tempo_busca_cv_segundos", "tempo_reajuste_segundos", "tempo_previsoes_metricas_treino_segundos"]:
        print(f"{campo}: {resumo.iloc[0][campo]:.3f} s.")
    print("\nMétricas no próprio treino completo, incluindo o próprio ponto na busca:")
    print(pd.read_csv(saida / "metricas_treino.csv")[[*METRICAS, "vn", "fp", "fn", "vp"]].to_string(index=False, float_format="%.6f"))
    print(f"\nBusca, modelo e resultados salvos em: {saida}", flush=True)
    print("Nenhuma previsão ou métrica do teste reservado foi calculada. Dados e divisões apenas lidos.", flush=True)


def main():
    os.environ["PYTHONUNBUFFERED"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, choices=["cdc", "cedulas"])
    parser.add_argument("--processos", type=int, choices=[1, 2, 3, 4], default=4)
    parser.add_argument("--saida", type=Path, help="Pasta exclusiva; padrão: results/knn/<base>.")
    args = parser.parse_args()
    saida = (args.saida if args.saida is not None else PROJETO / "results" / "knn" / args.base).resolve()
    try:
        executar(args.base, args.processos, saida)
    except (OSError, ValueError, KeyError, TypeError) as erro:
        print(f"Não foi possível concluir o KNN: {erro}", flush=True)
        return 1
    except KeyboardInterrupt:
        print("\nExecução interrompida. Etapas concluídas com manifestos serão conferidas ao repetir o mesmo comando.", flush=True)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Seleciona uma SVM por validação cruzada e reajusta sem avaliar o teste reservado."""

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
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from conferir_dados import PASTA_RAW
from dados_experimento import PASTA_DIVISOES, avaliar_previsoes, carregar_treinos
from preparar_divisoes import PROJETO, assinatura
from svm_experimento import SVCVerificada, pontuar
from treinar_regressao_logistica import METRICAS, carregar_referencia, pesos_classes


VALORES_C = [0.1, 1.0]
VALORES_GAMMA = ["scale", 0.1]
TOL = 1e-3
CACHE_MB = 512
FONTES = [
    "treinar_svm.py", "svm_experimento.py", "treinar_regressao_logistica.py",
    "dados_experimento.py", "conferir_dados.py", "preparar_divisoes.py",
]


def grade(kernel):
    valores = {"classificador__C": VALORES_C}
    if kernel == "rbf":
        valores["classificador__gamma"] = VALORES_GAMMA
    return valores


def criar_pipeline(nome, kernel):
    return Pipeline([
        ("escala", StandardScaler()),
        ("classificador", SVCVerificada(
            kernel=kernel, class_weight="balanced" if nome == "cdc" else None,
            tol=TOL, cache_size=CACHE_MB, max_iter=-1,
        )),
    ])


def ajustar_busca(nome, kernel, treino, processos, verbose=2):
    busca = GridSearchCV(
        criar_pipeline(nome, kernel), grade(kernel), scoring=pontuar,
        refit=False, cv=treino["cv"], n_jobs=processos,
        pre_dispatch=processos, return_train_score=True,
        error_score="raise", verbose=verbose,
    )
    inicio = perf_counter()
    with threadpool_limits(limits=1), parallel_config(backend="loky", inner_max_num_threads=1):
        busca.fit(treino["X"], treino["y"])
    return busca.cv_results_, perf_counter() - inicio


def escolher_indice(resultados):
    escores = np.asarray(resultados["mean_test_f1_macro"], dtype=float)
    if escores.size == 0 or not np.isfinite(escores).all():
        raise ValueError("A busca contém escores ausentes ou não finitos.")
    # np.argmax retorna a primeira posição no empate exato, seguindo a grade.
    return int(np.argmax(escores))


def organizar_busca(nome, kernel, resultados, treino):
    campos = [*avaliar_previsoes([0, 1], [0, 1]), "tempo_avaliacao_segundos"]
    resumo, dobras = [], []
    for candidato, parametros in enumerate(resultados["params"]):
        c = float(parametros["classificador__C"])
        gamma = parametros.get("classificador__gamma", "nao_aplicavel")
        linha = {"base": nome, "kernel": kernel, "C": c, "gamma": gamma,
                 "posicao_f1_macro": int(resultados["rank_test_f1_macro"][candidato])}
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
            peso_0, peso_1 = pesos_classes(nome, treino["y"].iloc[ajuste])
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
                dobras.append({
                    "base": nome, "kernel": kernel, "C": c, "gamma": gamma,
                    "rodada": rodada + 1, "avaliacao": etapa,
                    "n_ajuste": len(ajuste), "n_avaliacao": len(indices),
                    "peso_classe_0_no_ajuste": float(peso_0),
                    "peso_classe_1_no_ajuste": float(peso_1), **medidas,
                })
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
    escala, svc = modelo.named_steps["escala"], modelo.named_steps["classificador"]
    np.testing.assert_array_equal(svc.classes_, [0, 1])
    if svc.fit_status_ != 0 or int(escala.n_samples_seen_) != len(treino["y"]):
        raise ValueError("O modelo salvo não representa um ajuste convergido no treino completo.")
    if svc.n_features_in_ != treino["X"].shape[1] or modelo.feature_names_in_.tolist() != treino["X"].columns.tolist():
        raise ValueError("As entradas do modelo não correspondem ao treino.")
    if any(modelo.get_params()[chave] != valor for chave, valor in parametros.items()):
        raise ValueError("Os parâmetros do modelo não correspondem à seleção salva.")


def ajustar_final(nome, kernel, treino, parametros):
    modelo = criar_pipeline(nome, kernel).set_params(**parametros)
    inicio = perf_counter()
    with threadpool_limits(limits=1):
        modelo.fit(treino["X"], treino["y"])
    conferir_modelo(modelo, treino, parametros)
    return modelo, perf_counter() - inicio


def salvar_finais(saida, contexto, vinculos, modelo, treino, resultados, meta_busca, meta_modelo, referencia):
    arquivos = ["previsoes_treino.csv", "metricas_treino.csv", "resumo.csv", "vetores_suporte.csv"]
    if contexto["kernel"] == "linear":
        arquivos.append("coeficientes.csv")
    if any((saida / nome).exists() for nome in arquivos):
        raise ValueError("Há arquivos finais sem manifesto de conclusão. Preserve-os para conferência antes de retomar.")
    print("Calculando previsões e métricas no treino completo...", flush=True)
    inicio = perf_counter()
    with threadpool_limits(limits=1):
        previstas = modelo.predict(treino["X"])
        medidas = avaliar_previsoes(treino["y"], previstas)
    duracao = perf_counter() - inicio
    indice = escolher_indice(resultados)
    svc, escala = modelo.named_steps["classificador"], modelo.named_steps["escala"]
    c = float(resultados["params"][indice]["classificador__C"])
    gamma = resultados["params"][indice].get("classificador__gamma", "nao_aplicavel")
    pd.DataFrame({
        "indice_linha": treino["indices_originais"], "perfil": treino["perfis"],
        "classe_real": treino["y"].to_numpy(), "classe_prevista": previstas,
    }).to_csv(saida / "previsoes_treino.csv", index=False, mode="x")
    pd.DataFrame([{"base": contexto["base"], "kernel": contexto["kernel"], "C": c,
                   "gamma": gamma, "avaliacao": "treino_completo", "observacoes": len(previstas), **medidas}]).to_csv(saida / "metricas_treino.csv", index=False, mode="x")
    resumo = {
        "base": contexto["base"], "kernel": contexto["kernel"], "C_selecionado": c,
        "gamma_selecionado": gamma,
        "f1_macro_validacao": float(resultados["mean_test_f1_macro"][indice]),
        "desvio_padrao_validacao_ddof_0": float(resultados["std_test_f1_macro"][indice]),
        "f1_macro_referencia_validacao": float(referencia.loc[contexto["base"], "f1_macro"]),
        "f1_macro_treino_completo": medidas["f1_macro"], "acuracia_treino_completo": medidas["acuracia"],
        "vetores_suporte": int(svc.n_support_.sum()),
        "tempo_busca_cv_segundos": meta_busca["tempo_busca_cv_segundos"],
        "tempo_reajuste_segundos": meta_modelo["tempo_reajuste_segundos"],
        "tempo_previsoes_metricas_treino_segundos": duracao,
    }
    pd.DataFrame([resumo]).to_csv(saida / "resumo.csv", index=False, mode="x")
    suporte = svc.support_
    pd.DataFrame({
        "indice_linha": treino["indices_originais"][suporte], "perfil": treino["perfis"][suporte],
        "classe_real": treino["y"].iloc[suporte].to_numpy(), "coeficiente_dual_com_sinal": svc.dual_coef_[0],
    }).to_csv(saida / "vetores_suporte.csv", index=False, mode="x")
    if contexto["kernel"] == "linear":
        pd.DataFrame({
            "entrada": treino["X"].columns, "coeficiente_padronizado": svc.coef_[0],
            "media_treino": escala.mean_, "escala_treino": escala.scale_,
            "variancia_escala_ddof_0": escala.var_,
        }).to_csv(saida / "coeficientes.csv", index=False, mode="x")
    escrever_json(saida / "metadados.json", {
        "contexto": contexto, "vinculos": vinculos, "concluido": True,
        "avaliacao_teste_realizada": False, "classe_positiva": 1, "zero_division": 0,
        "selecao": "maior media de F1 macro de validacao; primeira configuracao no empate exato",
        "desvio_padrao_validacao": "ddof=0; descritivo, nao e intervalo de confianca",
        "previsoes_salvas": "somente treino completo; observacoes usadas no reajuste",
        "artefatos_sha256": hashes(saida, arquivos),
    })


def executar(nome, kernel, processos, saida, verbose=2):
    protegidas = [PASTA_RAW.resolve(), PASTA_DIVISOES.resolve()]
    protegidas += [(PROJETO / "results" / pasta).resolve() for pasta in ["referencia", "regressao_logistica", "piloto_svm"]]
    if any(saida.is_relative_to(pasta) for pasta in protegidas) or saida == (PROJETO / "results").resolve():
        raise ValueError("Escolha uma saída exclusiva para a busca, fora dos dados, divisões e resultados anteriores.")
    print("Conferindo dados, perfis, divisões e referência...", flush=True)
    treinos, procedencia = carregar_treinos()
    treino = treinos[nome]
    referencia, referencia_sha = carregar_referencia(procedencia)
    contexto = {
        "formato": 1, "base": nome, "kernel": kernel, "grade": grade(kernel),
        "dobras": 3, "processos_busca": processos, "threads_numericas_por_processo": 1,
        "tol": TOL, "cache_size_MiB_por_ajuste": CACHE_MB,
        "pesos_classes": "balanced" if nome == "cdc" else "uniformes",
        "metricas": "sem ponderacao; pesos de classes somente no ajuste",
        "avaliacao_teste_realizada": False, **procedencia,
        "referencia_metadados_sha256": referencia_sha,
        "codigo_sha256": {arquivo: assinatura(PROJETO / "scripts" / arquivo) for arquivo in FONTES},
        "versoes": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "joblib": joblib.__version__},
    }
    print(f"\nBase: {nome} | kernel: {kernel} | treino: {len(treino['y'])} | entradas: {treino['X'].shape[1]}", flush=True)
    print(f"Grade: {grade(kernel)} | três dobras salvas | até {processos} processos.", flush=True)
    busca_meta = saida / "metadados_busca.json"
    if busca_meta.exists():
        meta_busca = ler_etapa(saida, busca_meta.name, contexto)
        resultados = joblib.load(saida / "resultados_cv.joblib")
        print("Busca completa já salva e conferida; reutilizando a seleção sem repetir as dobras.", flush=True)
    else:
        if saida.exists() and (not saida.is_dir() or any(saida.iterdir())):
            raise ValueError("A pasta contém arquivos sem uma busca válida concluída. Preserve-os e use --saida para outro destino.")
        resultados, duracao = ajustar_busca(nome, kernel, treino, processos, verbose)
        indice = escolher_indice(resultados)
        tabela, dobras = organizar_busca(nome, kernel, resultados, treino)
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
    tabela = pd.read_csv(saida / "busca.csv")
    colunas = ["C", "gamma", "f1_macro_dobra_1", "f1_macro_dobra_2", "f1_macro_dobra_3", "media_validacao_f1_macro", "desvio_padrao_validacao_f1_macro"]
    print("\nF1 macro na validação:")
    print(tabela[colunas].to_string(index=False, float_format="%.6f"), flush=True)
    print(f"Configuração selecionada: {parametros}", flush=True)

    modelo_meta = saida / "metadados_modelo.json"
    vinculo_busca = {"metadados_busca_sha256": assinatura(busca_meta)}
    if modelo_meta.exists():
        meta_modelo = ler_etapa(saida, modelo_meta.name, contexto, vinculo_busca)
    else:
        if (saida / "modelo.joblib").exists():
            raise ValueError("Há um modelo sem manifesto válido. Preserve-o para conferência antes de retomar.")
        print(f"Iniciando um novo fit em todo o treino: {len(treino['y'])} observações.", flush=True)
        modelo, duracao = ajustar_final(nome, kernel, treino, parametros)
        salvar_objeto(saida / "modelo.joblib", modelo)
        svc, escala = modelo.named_steps["classificador"], modelo.named_steps["escala"]
        meta_modelo = {
            "contexto": contexto, "vinculos": vinculo_busca,
            "tempo_reajuste_segundos": duracao, "observacoes_reajuste": len(treino["y"]),
            "entradas": treino["X"].columns.tolist(), "parametros_classificador": svc.get_params(deep=False),
            "classes": svc.classes_.tolist(), "vetores_suporte_por_classe": svc.n_support_.tolist(),
            "iteracoes_solver": svc.n_iter_.tolist(), "fit_status": int(svc.fit_status_),
            "intercepto_padronizado": svc.intercept_.tolist(),
            "gamma_efetivo": float(svc._gamma) if kernel == "rbf" else None,
            "pesos_classes_reajuste": svc.class_weight_.tolist(),
            "escala": {"n_observacoes": int(escala.n_samples_seen_), "media": escala.mean_.tolist(), "variancia_ddof_0": escala.var_.tolist(), "escala": escala.scale_.tolist()},
            "artefatos_sha256": hashes(saida, ["modelo.joblib"]),
        }
        escrever_json(modelo_meta, meta_modelo)
        print(f"Modelo reajustado salvo. Tempo: {duracao:.2f} s.", flush=True)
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
    print(resumo[["base", "kernel", "C_selecionado", "gamma_selecionado", "f1_macro_validacao", "desvio_padrao_validacao_ddof_0"]].to_string(index=False, float_format="%.6f"), flush=True)
    print(f"F1 macro médio da referência: {resumo.iloc[0]['f1_macro_referencia_validacao']:.6f}.")
    print(f"Vetores de suporte por classe: {meta_modelo['vetores_suporte_por_classe']} | iterações: {meta_modelo['iteracoes_solver']} | fit_status_: {meta_modelo['fit_status']}.")
    print(f"Observações usadas para aprender a escala final: {meta_modelo['escala']['n_observacoes']}.")
    print(f"Pesos de classes no reajuste: {meta_modelo['pesos_classes_reajuste']}.")
    for campo in ["tempo_busca_cv_segundos", "tempo_reajuste_segundos", "tempo_previsoes_metricas_treino_segundos"]:
        print(f"{campo}: {resumo.iloc[0][campo]:.3f} s.")
    print("\nMétricas no treino completo, usado no reajuste:")
    print(pd.read_csv(saida / "metricas_treino.csv")[[*METRICAS, "vn", "fp", "fn", "vp"]].to_string(index=False, float_format="%.6f"))
    print(f"\nBusca, modelo e resultados salvos em: {saida}", flush=True)
    print("Nenhuma previsão ou métrica do teste reservado foi calculada. Dados e divisões apenas lidos.", flush=True)


def main():
    # Os processos de validação herdam essa opção e exibem o progresso sem atraso de buffer.
    os.environ["PYTHONUNBUFFERED"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, choices=["cdc", "cedulas"])
    parser.add_argument("--kernel", required=True, choices=["linear", "rbf"])
    parser.add_argument("--processos", type=int, choices=[1, 2, 3, 4], default=4)
    parser.add_argument("--saida", type=Path, help="Pasta exclusiva; padrão: results/svm_<kernel>/<base>.")
    args = parser.parse_args()
    saida = (args.saida if args.saida is not None else PROJETO / "results" / f"svm_{args.kernel}" / args.base).resolve()
    try:
        executar(args.base, args.kernel, args.processos, saida)
    except (OSError, ValueError, KeyError, TypeError, ConvergenceWarning) as erro:
        print(f"Não foi possível concluir a SVM: {erro}", flush=True)
        return 1
    except KeyboardInterrupt:
        print("\nExecução interrompida. Etapas concluídas com manifestos serão conferidas ao repetir o mesmo comando.", flush=True)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())

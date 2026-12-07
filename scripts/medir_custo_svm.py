"""Mede uma configuração de SVC na primeira dobra salva, sem avaliar o teste."""

import argparse
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from conferir_dados import PASTA_RAW
from dados_experimento import PASTA_DIVISOES, avaliar_previsoes, carregar_treinos
from preparar_divisoes import PROJETO, assinatura


TOL = 1e-3
CACHE_MB = 512
METRICAS = [
    "acuracia", "precisao_0", "revocacao_0", "f1_0",
    "precisao_1", "revocacao_1", "f1_1", "f1_macro",
]


def ajustar_piloto(nome, treino, kernel, c=1.0, gamma="scale"):
    """Ajusta somente nas duas partes complementares à validação da rodada 1."""
    ajuste, validacao = treino["cv"][0]
    X, y = treino["X"], treino["y"]
    if np.intersect1d(treino["perfis"][ajuste], treino["perfis"][validacao]).size:
        raise ValueError("Um perfil foi compartilhado entre ajuste e validação.")
    modelo = Pipeline([
        ("escala", StandardScaler()),
        ("classificador", SVC(
            kernel=kernel, C=c, gamma=gamma,
            class_weight="balanced" if nome == "cdc" else None,
            tol=TOL, cache_size=CACHE_MB, max_iter=-1,
        )),
    ])
    medidas, previsoes, tempos = [], [], {}
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        inicio = perf_counter()
        modelo.fit(X.iloc[ajuste], y.iloc[ajuste])
        tempos["ajuste_pipeline_segundos"] = perf_counter() - inicio
        classificador, escala = modelo.named_steps["classificador"], modelo.named_steps["escala"]
        if classificador.fit_status_ != 0:
            raise ValueError("A SVM não terminou o ajuste com status de convergência válido.")
        np.testing.assert_array_equal(classificador.classes_, [0, 1])
        if int(escala.n_samples_seen_) != len(ajuste):
            raise ValueError("A padronização não foi aprendida somente nas linhas do ajuste.")
        print(f"Ajuste concluído em {tempos['ajuste_pipeline_segundos']:.3f} s. Calculando previsões...", flush=True)
        for etapa, indices in [("ajuste_dobra_1", ajuste), ("validacao_1", validacao)]:
            inicio = perf_counter()
            previstas = modelo.predict(X.iloc[indices])
            valores = avaliar_previsoes(y.iloc[indices], previstas)
            tempos[f"previsao_e_metricas_{etapa}_segundos"] = perf_counter() - inicio
            medidas.append({"avaliacao": etapa, "n_ajuste": len(ajuste), "n_avaliacao": len(indices), **valores})
            previsoes.append(pd.DataFrame({
                "avaliacao": etapa,
                "indice_linha": treino["indices_originais"][indices],
                "perfil": treino["perfis"][indices],
                "classe_real": y.iloc[indices].to_numpy(), "classe_prevista": previstas,
            }))
    return modelo, pd.DataFrame(medidas), pd.concat(previsoes, ignore_index=True), tempos


def executar(nome, kernel, c, gamma, saida):
    protegidas = [PASTA_RAW.resolve(), PASTA_DIVISOES.resolve()]
    protegidas.extend((PROJETO / "results" / pasta).resolve() for pasta in ["referencia", "regressao_logistica"])
    if any(saida.is_relative_to(pasta) for pasta in protegidas):
        raise ValueError("Escolha uma saída fora dos dados, divisões, referência e resultados da regressão logística.")
    if saida.exists() and (not saida.is_dir() or any(saida.iterdir())):
        raise ValueError("A saída deve ser uma pasta nova ou vazia. Use --saida para preservar a execução anterior.")

    print("Piloto de custo de SVM: uma configuração e somente a rodada 1.", flush=True)
    print("Conferindo dados, perfis e divisões salvas...", flush=True)
    treinos, procedencia = carregar_treinos()
    treino = treinos[nome]
    ajuste, validacao = treino["cv"][0]
    print(f"\nBase: {nome} | entradas: {treino['X'].shape[1]}", flush=True)
    print(f"Ajuste: {len(ajuste)} observações | validação: {len(validacao)} observações.", flush=True)
    print("Treinamento nas partes 2 e 3; avaliação na parte 1 do treino preservado.", flush=True)
    print(f"SVC: kernel={kernel}, C={c:g}" + (f", gamma={gamma}" if kernel == "rbf" else "; gamma não se aplica ao kernel linear."), flush=True)
    print(f"Pesos de classes: {'balanced' if nome == 'cdc' else 'uniformes'}. Cache: {CACHE_MB} MiB por ajuste.", flush=True)
    print(f"StandardScaler dentro do Pipeline; tol={TOL:g}; sem limite de iterações; execução sequencial.", flush=True)
    print("Iniciando um único fit. Não há busca nem reajuste no treino completo neste comando.", flush=True)
    modelo, medidas, previsoes, tempos = ajustar_piloto(nome, treino, kernel, c, gamma)
    classificador, escala = modelo.named_steps["classificador"], modelo.named_steps["escala"]
    print("\nContagens: linhas reais; colunas previstas; classe positiva 1.")
    print(medidas[["avaliacao", "n_ajuste", "n_avaliacao", "vn", "fp", "fn", "vp"]].to_string(index=False))
    print("\nMétricas desta rodada (não são médias de validação):")
    print(medidas[["avaliacao", *METRICAS]].to_string(index=False, float_format="%.6f"))
    print("Precisão indefinida quando a classe não é prevista: registrada como 0 (zero_division=0).")
    print(f"\nVetores de suporte por classe, ordem 0 e 1: {classificador.n_support_.tolist()}.")
    print(f"Iterações do solver: {classificador.n_iter_.tolist()} | fit_status_: {classificador.fit_status_}.")
    print(f"Observações usadas para aprender a escala: {int(escala.n_samples_seen_)}.")
    print(f"Pesos no ajuste, ordem 0 e 1: {classificador.class_weight_.tolist()}.")
    print("\nTempos medidos:")
    for campo, valor in tempos.items():
        print(f"  {campo}: {valor:.6f} s")

    saida.mkdir(parents=True, exist_ok=True)
    medidas.to_csv(saida / "metricas.csv", index=False, mode="x")
    previsoes.to_csv(saida / "previsoes.csv", index=False, mode="x")
    metadados = {
        "formato": 1, "atividade": "piloto de custo; uma configuracao e uma rodada",
        "base": nome, "rodada": 1, "partes_ajuste": [2, 3], "parte_validacao": 1,
        "n_ajuste": len(ajuste), "n_validacao": len(validacao),
        "entradas": treino["X"].columns.tolist(),
        "parametros_classificador": classificador.get_params(deep=False),
        "gamma_aplicavel": kernel == "rbf", "classes": classificador.classes_.tolist(),
        "pesos_classes_no_ajuste": classificador.class_weight_.tolist(),
        "vetores_suporte_por_classe": classificador.n_support_.tolist(),
        "iteracoes_solver": classificador.n_iter_.tolist(), "fit_status": int(classificador.fit_status_),
        "escala": {"n_observacoes": int(escala.n_samples_seen_), "media": escala.mean_.tolist(), "variancia_ddof_0": escala.var_.tolist(), "escala": escala.scale_.tolist()},
        "tempos": tempos, "tempo_exclui": "leitura e conferencia de dados, escrita e impressao dos resultados",
        "threads_numericas": 1, "processos": 1, "classe_positiva": 1, "zero_division": 0,
        "selecao_realizada": False, "reajuste_treino_completo_realizado": False,
        "avaliacao_teste_realizada": False, "modelo_final": False,
        "metricas": "sem pesos; pesos de classes aplicados somente no treinamento",
        "projecao_busca": "nao calculada; uma configuracao e uma rodada nao medem todo o custo",
        **procedencia,
        "versoes": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
        "codigo_sha256": {arquivo: assinatura(PROJETO / "scripts" / arquivo) for arquivo in ["medir_custo_svm.py", "dados_experimento.py", "conferir_dados.py", "preparar_divisoes.py"]},
        "artefatos_sha256": {arquivo: assinatura(saida / arquivo) for arquivo in ["metricas.csv", "previsoes.csv"]},
    }
    with (saida / "metadados.json").open("x", encoding="utf-8") as arquivo:
        json.dump(metadados, arquivo, ensure_ascii=False, indent=2)
        arquivo.write("\n")
    print(f"\nPiloto salvo em: {saida}")
    print("Esta rodada não seleciona C ou gamma e não produz o modelo final.")
    print("O tempo não será extrapolado entre bases nem tomado como garantia para outras configurações.")
    print("Nenhuma previsão ou métrica do teste reservado foi calculada. Dados e divisões apenas lidos.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, choices=["cdc", "cedulas"])
    parser.add_argument("--kernel", required=True, choices=["linear", "rbf"])
    parser.add_argument("--C", dest="c", type=float, choices=[0.1, 1.0], default=1.0)
    parser.add_argument("--gamma", choices=["scale", "0.1"], help="Somente para RBF; padrão: scale.")
    parser.add_argument("--saida", type=Path, help="Pasta nova ou vazia; o padrão identifica base, kernel e configuração em results/piloto_svm.")
    args = parser.parse_args()
    if args.kernel == "linear" and args.gamma is not None:
        parser.error("--gamma se aplica somente a --kernel rbf.")
    gamma = 0.1 if args.gamma == "0.1" else "scale"
    identificador = f"{args.base}_{args.kernel}_C_{args.c:g}"
    if args.kernel == "rbf":
        identificador += f"_gamma_{gamma}"
    saida = (args.saida if args.saida is not None else PROJETO / "results" / "piloto_svm" / identificador).resolve()
    try:
        executar(args.base, args.kernel, args.c, gamma, saida)
    except (OSError, ValueError, KeyError, TypeError, ConvergenceWarning) as erro:
        print(f"Não foi possível concluir o piloto de SVM: {erro}", flush=True)
        return 1
    except KeyboardInterrupt:
        print("\nPiloto interrompido; esta execução não constitui um ajuste concluído.", flush=True)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())

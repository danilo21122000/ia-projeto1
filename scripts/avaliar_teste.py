"""Avalia os classificadores preservados no teste, sem novos ajustes ou seleção."""

import argparse
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn import config_context
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from conferir_dados import carregar_bases
from consolidar_validacao import BASES, METODOS, ROTULOS, conferir_contexto, ler_csv
from dados_experimento import avaliar_previsoes, carregar_treinos
from preparar_divisoes import PROJETO, assinatura, conferir_indices, identificar_perfis
from treinar_regressao_logistica import METRICAS, carregar_referencia


LOTE = 512
ROTULOS = {"referencia": "Referência", **ROTULOS}
FONTES = ["avaliar_teste.py", "consolidar_validacao.py", "dados_experimento.py",
          "conferir_dados.py", "preparar_divisoes.py", "treinar_regressao_logistica.py",
          "svm_experimento.py"]
BOOTSTRAP_POSTERIOR = {
    "estatistica": "F1 macro de A menos F1 macro de B; dupla escolhida pela validacao",
    "unidade": "perfil exato de todas as entradas; alvo excluido",
    "sorteio": "perfis com igual probabilidade, com reposicao; todas as linhas do perfil juntas",
    "perfis_por_reamostragem": "mesma quantidade de perfis distintos do teste original",
    "pareamento": "mesmos perfis e repeticoes para A e B",
    "calculo": "F1 das contagens de todas as linhas selecionadas; nao media dos F1 por perfil",
    "estratificacao_adicional": False, "reamostragem_dentro_do_perfil": False,
    "n_reamostragens": 5000, "semente": 42, "nivel_nominal": 0.95,
    "intervalo": "percentil", "quantis": [0.025, 0.975], "interpolacao_quantile": "linear",
    "rotulos": [0, 1], "zero_division": 0, "descartar_reamostragens": False,
    "novos_ajustes": False, "escopo": "condicionado aos modelos ja treinados",
    "limitacoes": "perfis nao identificam individuos; independencia entre perfis e representatividade nao garantidas",
    "multiplicidade": "intervalos individuais por base, sem garantia de cobertura simultanea",
}


def ler_json(caminho):
    return json.loads(caminho.read_text(encoding="utf-8"))


def salvar_json(caminho, objeto):
    with caminho.open("x", encoding="utf-8") as arquivo:
        json.dump(objeto, arquivo, ensure_ascii=False, indent=2)
        arquivo.write("\n")


def conferir_hashes(pasta, hashes):
    for nome, esperado in hashes.items():
        caminho = (pasta / nome).resolve()
        if not caminho.is_relative_to(pasta.resolve()) or assinatura(caminho) != esperado:
            raise ValueError(f"Arquivo alterado, incompleto ou inválido: {nome}.")


def conferir_selecao(procedencia, referencia_sha):
    pasta = PROJETO / "results/selecao_validacao"
    meta = ler_json(pasta / "metadados.json")
    conferir_hashes(pasta, meta["artefatos_sha256"])
    conferir_hashes(PROJETO, meta["entradas_sha256"])
    conferir_hashes(PROJETO / "scripts", meta["codigo_sha256"])
    if (any(meta[campo] != valor for campo, valor in procedencia.items())
            or meta["referencia_metadados_sha256"] != referencia_sha
            or meta["avaliacao_teste_realizada"] is not False
            or meta["ajustes_ou_previsoes_executados"] is not False):
        raise ValueError("A seleção não corresponde à procedência anterior ao teste.")
    selecao = ler_json(pasta / "comparacoes_planejadas.json")
    tabela = ler_csv(pasta / "resumo_validacao.csv")
    esperados = {(base, metodo) for base in BASES for metodo in METODOS}
    if (len(tabela) != 8 or set(zip(tabela["base"], tabela["metodo"])) != esperados
            or selecao["avaliacao_teste_realizada"] is not False):
        raise ValueError("Faltam os oito modelos selecionados antes do teste.")
    colunas = ["base", "metodo", "parametros", "modelo", "modelo_sha256"]
    if selecao["modelos"] != tabela[colunas].to_dict(orient="records"):
        raise ValueError("Os modelos vinculados não correspondem à consolidação.")
    for base in BASES:
        parte = tabela.loc[tabela["base"].eq(base)]
        if parte["ordem_validacao"].tolist() != [1, 2, 3, 4] or not parte["media_validacao_f1_macro"].is_monotonic_decreasing:
            raise ValueError("A ordenação não corresponde à validação registrada.")
        dupla = selecao["comparacoes"][base]
        if [dupla["metodo_a"], dupla["metodo_b"]] != parte["metodo"].head(2).tolist():
            raise ValueError("A dupla registrada não corresponde às duas maiores médias.")
        for metodo in METODOS:
            pasta_metodo = PROJETO / "results" / metodo
            if metodo != "regressao_logistica":
                pasta_metodo /= base
            final = ler_json(pasta_metodo / "metadados.json")
            contexto = final if metodo == "regressao_logistica" else final["contexto"]
            conferir_contexto(contexto, procedencia, referencia_sha)
    return tabela, selecao, assinatura(pasta / "metadados.json")


def separar_teste(dados, alvo, indices, treino):
    conferir_indices(indices, dados[alvo].to_numpy(), identificar_perfis(dados, alvo))
    originais = np.flatnonzero(indices["conjunto"].eq("teste").to_numpy())
    originais_treino = np.flatnonzero(indices["conjunto"].eq("treino").to_numpy())
    np.testing.assert_array_equal(originais_treino, treino["indices_originais"])
    perfis = indices.iloc[originais]["perfil"].to_numpy()
    if np.intersect1d(perfis, treino["perfis"]).size:
        raise ValueError("Há perfis compartilhados entre treino e teste.")
    teste = dados.iloc[originais].reset_index(drop=True)
    X = teste.drop(columns=[alvo])
    if X.columns.tolist() != treino["X"].columns.tolist():
        raise ValueError("As entradas do teste não correspondem às do treino.")
    return {"X": X, "y": teste[alvo], "indices_originais": originais, "perfis": perfis}


def preparar_avaliacao(base):
    treinos, procedencia = carregar_treinos()
    referencia, referencia_sha = carregar_referencia(procedencia)
    tabela, selecao, selecao_sha = conferir_selecao(procedencia, referencia_sha)
    treino = treinos[base]
    for nome, dados, alvo, _, _ in carregar_bases():
        if nome == base:
            indices = ler_csv(PROJETO / "results/divisoes" / f"{base}_indices.csv")
            teste = separar_teste(dados, alvo, indices, treino)
            break
    else:
        raise ValueError("Base não encontrada.")
    parte = tabela.loc[tabela["base"].eq(base)].copy()
    modelos = []
    for registro in parte.to_dict(orient="records"):
        metodo = registro["metodo"]
        pasta = PROJETO / "results" / metodo
        if metodo == "regressao_logistica":
            info = ler_json(pasta / "metadados.json")["bases"][base]
        else:
            info = ler_json(pasta / base / "metadados_modelo.json")
        registro["parametros_classificador"] = info["parametros_classificador"]
        modelos.append(registro)
    metricas_ref = ler_csv(PROJETO / "results/referencia/metricas.csv")
    ref = metricas_ref.loc[metricas_ref["base"].eq(base) & metricas_ref["avaliacao"].eq("treino_completo")]
    if len(ref) != 1:
        raise ValueError("Falta a avaliação da referência no treino completo.")
    classe = int(np.argmax(np.bincount(treino["y"], minlength=2)))
    if ref.iloc[0]["classe_prevista"] != classe:
        raise ValueError("A classe da referência não corresponde à maioria do treino.")
    ref_info = {"classe_prevista": classe, "parametros": '{"strategy": "most_frequent"}',
                "f1_macro_treino_completo": float(ref.iloc[0]["f1_macro"]),
                "acuracia_treino_completo": float(ref.iloc[0]["acuracia"]),
                "media_validacao_f1_macro": float(referencia.loc[base, "f1_macro"]),
                "media_validacao_acuracia": float(referencia.loc[base, "acuracia"])}
    contexto = {"formato": 1, "base": base, **procedencia,
        "selecao_metadados_sha256": selecao_sha, "referencia_metadados_sha256": referencia_sha,
        "n_treino": len(treino["y"]), "n_teste": len(teste["y"]),
        "perfis_teste": int(np.unique(teste["perfis"]).size), "entradas": treino["X"].columns.tolist(),
        "modelos": modelos, "referencia": ref_info, "comparacao": selecao["comparacoes"][base],
        "bootstrap_posterior": BOOTSTRAP_POSTERIOR,
        "classe_positiva": 1, "rotulos": [0, 1], "zero_division": 0,
        "lote_consultas": LOTE, "threads_numericas": 1, "memoria_trabalho_sklearn_MiB": 128,
        "reajustar_modelos_ou_escala": False, "selecionar_apos_teste": False,
        "codigo_sha256": {nome: assinatura(PROJETO / "scripts" / nome) for nome in FONTES},
        "versoes": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                    "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "joblib": joblib.__version__}}
    return contexto, treino, teste


def conferir_modelo(modelo, registro, treino):
    check_is_fitted(modelo)
    if list(modelo.named_steps) != ["escala", "classificador"]:
        raise ValueError("O modelo não possui o Pipeline esperado.")
    escala, classificador = modelo.named_steps["escala"], modelo.named_steps["classificador"]
    if int(escala.n_samples_seen_) != len(treino["y"]) or modelo.feature_names_in_.tolist() != treino["X"].columns.tolist():
        raise ValueError("A escala ou as entradas não correspondem ao treino completo.")
    np.testing.assert_array_equal(classificador.classes_, [0, 1])
    np.testing.assert_allclose(escala.mean_, treino["X"].mean().to_numpy(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(escala.var_, treino["X"].var(ddof=0).to_numpy(), rtol=1e-12, atol=1e-12)
    if classificador.get_params(deep=False) != registro["parametros_classificador"]:
        raise ValueError("O classificador difere dos parâmetros preservados.")
    metodo = registro["metodo"]
    classe = {"regressao_logistica": LogisticRegression, "svm_linear": SVC, "svm_rbf": SVC, "knn": KNeighborsClassifier}[metodo]
    if not isinstance(classificador, classe):
        raise ValueError("A classe do estimador não corresponde ao método selecionado.")
    selecionados = json.loads(registro["parametros"])
    if any(classificador.get_params()[nome] != valor for nome, valor in selecionados.items()):
        raise ValueError("Os hiperparâmetros diferem da seleção anterior ao teste.")
    if metodo.startswith("svm_") and (classificador.fit_status_ != 0 or classificador.kernel != metodo.removeprefix("svm_")):
        raise ValueError("A SVM não corresponde ao kernel e à convergência registrados.")
    if metodo == "knn":
        if classificador.n_samples_fit_ != len(treino["y"]) or classificador.algorithm != "brute":
            raise ValueError("Os vizinhos não correspondem ao ajuste completo preservado.")
        np.testing.assert_array_equal(classificador._y, treino["y"].to_numpy())
        np.testing.assert_array_equal(classificador._fit_X, escala.transform(treino["X"]))


def prever_teste(modelo, X):
    previstas = []
    with threadpool_limits(limits=1), config_context(working_memory=128):
        for numero, inicio in enumerate(range(0, len(X), LOTE), start=1):
            fim = min(inicio + LOTE, len(X))
            previstas.append(modelo.predict(X.iloc[inicio:fim]))
            if numero % 10 == 0 or fim == len(X):
                print(f"  Previsões: {fim} de {len(X)}.", flush=True)
    return np.concatenate(previstas)


def avaliar_metodo(metodo, registro, contexto, treino, teste, saida, protocolo_sha):
    manifesto = saida / f"metadados_{metodo}.json"
    pred_nome = f"previsoes_{metodo}.csv"
    if manifesto.exists():
        meta = ler_json(manifesto)
        if (meta["protocolo_sha256"] != protocolo_sha or meta["metodo"] != metodo or meta["base"] != contexto["base"]
                or meta["avaliacao_teste_realizada"] is not True or meta["modelo_reajustado"] is not False
                or meta["n_teste"] != len(teste["y"])):
            raise ValueError("A avaliação salva pertence a outro protocolo, método ou base.")
        conferir_hashes(saida, meta["artefatos_sha256"])
        pred = ler_csv(saida / pred_nome)
        for campo, esperado in [("indice_linha", teste["indices_originais"]), ("perfil", teste["perfis"]), ("classe_real", teste["y"])]:
            np.testing.assert_array_equal(pred[campo], esperado)
        medidas = avaliar_previsoes(pred["classe_real"], pred["classe_prevista"])
        for campo, esperado in medidas.items():
            np.testing.assert_allclose(meta["medidas"][campo], esperado, rtol=0, atol=1e-12)
        print(f"{ROTULOS[metodo]}: avaliação concluída já salva e conferida; sem repetir previsões.", flush=True)
        return meta
    if (saida / pred_nome).exists():
        raise ValueError(f"Há previsões parciais de {metodo} sem manifesto. Preserve a pasta para conferência.")
    print(f"\nAvaliando {ROTULOS[metodo]} no teste...", flush=True)
    if metodo == "referencia":
        modelo = None
    else:
        caminho = PROJETO / registro["modelo"]
        if not caminho.resolve().is_relative_to(PROJETO.resolve()) or assinatura(caminho) != registro["modelo_sha256"]:
            raise ValueError("O modelo foi alterado após a seleção.")
        modelo = joblib.load(caminho)
        conferir_modelo(modelo, registro, treino)
    inicio = perf_counter()
    previstas = (np.full(len(teste["y"]), contexto["referencia"]["classe_prevista"], dtype=int)
                 if modelo is None else prever_teste(modelo, teste["X"]))
    medidas = avaliar_previsoes(teste["y"], previstas)
    duracao = perf_counter() - inicio
    pd.DataFrame({"indice_linha": teste["indices_originais"], "perfil": teste["perfis"],
                  "classe_real": teste["y"].to_numpy(), "classe_prevista": previstas}).to_csv(saida / pred_nome, index=False, mode="x")
    meta = {"base": contexto["base"], "metodo": metodo, "protocolo_sha256": protocolo_sha,
            "avaliacao_teste_realizada": True, "modelo_reajustado": False,
            "n_teste": len(previstas), "medidas": medidas, "tempo_previsoes_metricas_segundos": duracao,
            "artefatos_sha256": {pred_nome: assinatura(saida / pred_nome)}}
    salvar_json(manifesto, meta)
    print(f"  Avaliação salva. F1 macro: {medidas['f1_macro']:.6f}; tempo de previsões e métricas: {duracao:.3f} s.", flush=True)
    return meta


def salvar_resumos(saida, contexto, avaliacoes, protocolo_sha):
    nomes = ["metricas_teste.csv", "comparacao_treino_validacao_teste.csv"]
    final = saida / "metadados.json"
    vinculos = {f"metadados_{a['metodo']}.json": assinatura(saida / f"metadados_{a['metodo']}.json") for a in avaliacoes}
    if final.exists():
        meta = ler_json(final)
        if (meta["protocolo_sha256"] != protocolo_sha or meta["avaliacoes_sha256"] != vinculos
                or meta["avaliacao_teste_realizada"] is not True or meta["novos_ajustes"] is not False
                or meta["bootstrap_executado"] is not False):
            raise ValueError("O resumo final pertence a outras avaliações.")
        conferir_hashes(saida, meta["artefatos_sha256"])
        return
    if any((saida / nome).exists() for nome in nomes):
        raise ValueError("Há resumos parciais sem manifesto final. Preserve-os para conferência.")
    linhas, comparacoes = [], []
    registros = {r["metodo"]: r for r in contexto["modelos"]}
    registros["referencia"] = contexto["referencia"]
    for avaliacao in avaliacoes:
        metodo = avaliacao["metodo"]
        registro, medidas = registros[metodo], avaliacao["medidas"]
        linhas.append({"base": contexto["base"], "metodo": metodo, "avaliacao": "teste_reservado",
                       "n_treino": contexto["n_treino"], "n_teste": contexto["n_teste"],
                       **medidas, "tempo_previsoes_metricas_segundos": avaliacao["tempo_previsoes_metricas_segundos"]})
        comparacoes.append({"base": contexto["base"], "metodo": metodo, "parametros": registro["parametros"],
            "f1_macro_treino": registro["f1_macro_treino_completo"],
            "f1_macro_validacao": registro["media_validacao_f1_macro"], "f1_macro_teste": medidas["f1_macro"],
            "acuracia_treino": registro["acuracia_treino_completo"],
            "acuracia_validacao": registro["media_validacao_acuracia"], "acuracia_teste": medidas["acuracia"]})
    pd.DataFrame(linhas).to_csv(saida / nomes[0], index=False, mode="x")
    pd.DataFrame(comparacoes).to_csv(saida / nomes[1], index=False, mode="x")
    salvar_json(final, {"formato": 1, "base": contexto["base"], "protocolo_sha256": protocolo_sha,
        "avaliacao_teste_realizada": True, "novos_ajustes": False, "bootstrap_executado": False,
        "avaliacoes_sha256": vinculos, "artefatos_sha256": {nome: assinatura(saida / nome) for nome in nomes}})


def executar(base, saida):
    protegidas = [PROJETO / "data", PROJETO / "scripts", PROJETO / "tests"]
    protegidas += [PROJETO / "results" / pasta for pasta in ["divisoes", "referencia", "selecao_validacao", "piloto_svm", *METODOS]]
    if saida == (PROJETO / "results").resolve() or any(saida.is_relative_to(p.resolve()) for p in protegidas):
        raise ValueError("Escolha uma pasta exclusiva para a avaliação, fora das fontes e resultados anteriores.")
    print("Conferindo dados, divisões, seleção registrada e modelos preservados...", flush=True)
    contexto, treino, teste = preparar_avaliacao(base)
    protocolo = saida / "protocolo_avaliacao.json"
    if protocolo.exists():
        if ler_json(protocolo) != contexto:
            raise ValueError("A pasta pertence a outro código, ambiente ou protocolo. Preserve-a e use --saida para outro destino.")
    else:
        if saida.exists() and (not saida.is_dir() or any(saida.iterdir())):
            raise ValueError("A pasta contém arquivos sem protocolo válido. Preserve-a para conferência.")
        saida.mkdir(parents=True, exist_ok=True)
        salvar_json(protocolo, contexto)
    protocolo_sha = assinatura(protocolo)
    print(f"\nBase: {base} | treino preservado: {contexto['n_treino']} | teste: {contexto['n_teste']} | perfis de teste: {contexto['perfis_teste']}", flush=True)
    print("Protocolo de avaliação e comparação posterior registrado antes das previsões.")
    print("Referência e quatro classificadores; escala aprendida no treino; sem novos fits.")
    print(f"Consultas sequenciais em lotes de até {LOTE}; uma thread numérica.", flush=True)
    avaliacoes = [avaliar_metodo("referencia", None, contexto, treino, teste, saida, protocolo_sha)]
    for registro in contexto["modelos"]:
        avaliacoes.append(avaliar_metodo(registro["metodo"], registro, contexto, treino, teste, saida, protocolo_sha))
    salvar_resumos(saida, contexto, avaliacoes, protocolo_sha)
    metricas = ler_csv(saida / "metricas_teste.csv")
    print("\nMatrizes do teste: linhas reais, colunas previstas; ordem 0 e 1; classe positiva 1.")
    print(metricas[["metodo", "vn", "fp", "fn", "vp"]].to_string(index=False))
    print("\nMétricas do teste:")
    print(metricas[["metodo", *METRICAS]].to_string(index=False, float_format="%.6f"))
    print("Denominador zero: zero_division=0, com indicadores de definição nos arquivos.")
    print("\nF1 macro no treino, validação e teste:")
    print(ler_csv(saida / "comparacao_treino_validacao_teste.csv")[["metodo", "f1_macro_treino", "f1_macro_validacao", "f1_macro_teste"]].to_string(index=False, float_format="%.6f"))
    print(f"\nResultados salvos em: {saida}")
    print("Modelos, dados, divisões e seleção preservados. Nenhum modelo ou padronizador foi reajustado.")
    print("O bootstrap ainda não foi executado; seu protocolo e a dupla permanecem registrados antes desta avaliação.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, choices=BASES)
    parser.add_argument("--saida", type=Path, help="Pasta exclusiva; padrão: results/teste/<base>.")
    args = parser.parse_args()
    saida = (args.saida or PROJETO / "results/teste" / args.base).resolve()
    try:
        executar(args.base, saida)
    except (OSError, ValueError, KeyError, TypeError, AssertionError) as erro:
        print(f"Não foi possível concluir a avaliação: {erro}", flush=True)
        return 1
    except KeyboardInterrupt:
        print("\nExecução interrompida. Avaliações concluídas com manifestos serão conferidas ao repetir o comando.", flush=True)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())

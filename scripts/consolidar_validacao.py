"""Consolida as buscas concluídas e registra comparações antes da avaliação de teste."""

import argparse
import json
from pathlib import Path
import platform
import sys

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn

from dados_experimento import carregar_treinos
from preparar_divisoes import PROJETO, assinatura
from treinar_regressao_logistica import METRICAS, carregar_referencia


BASES = ["cdc", "cedulas"]
METODOS = ["regressao_logistica", "svm_linear", "svm_rbf", "knn"]
ROTULOS = dict(zip(METODOS, ["Regressão logística", "SVM linear", "SVM RBF", "KNN"]))


def ler_csv(caminho):
    # Preserva os floats gravados, inclusive diferenças menores que o arredondamento de exibição.
    campos = [f"f1_macro_dobra_{i}" for i in range(1, 4)]
    campos += ["media_validacao_f1_macro", "desvio_padrao_validacao_f1_macro"]
    return pd.read_csv(caminho, converters={campo: float for campo in campos})


def conferir_manifesto(pasta, nome, entradas):
    caminho = pasta / nome
    meta = json.loads(caminho.read_text(encoding="utf-8"))
    entradas[str(caminho.relative_to(PROJETO))] = assinatura(caminho)
    for arquivo, esperado in meta["artefatos_sha256"].items():
        artefato = (pasta / arquivo).resolve()
        if not artefato.is_relative_to(pasta.resolve()) or assinatura(artefato) != esperado:
            raise ValueError(f"Artefato alterado ou inválido: {pasta.name}/{arquivo}.")
        entradas[str(artefato.relative_to(PROJETO))] = esperado
    return meta


def conferir_contexto(contexto, procedencia, referencia_sha):
    for campo, esperado in procedencia.items():
        if contexto[campo] != esperado:
            raise ValueError("Há resultados produzidos com dados ou divisões diferentes.")
    if contexto["avaliacao_teste_realizada"] is not False or contexto["dobras"] != 3:
        raise ValueError("São necessárias três dobras e resultados anteriores ao teste.")
    if contexto["referencia_metadados_sha256"] != referencia_sha:
        raise ValueError("A referência dos resultados não corresponde à conferida.")
    for arquivo, esperado in contexto["codigo_sha256"].items():
        if assinatura(PROJETO / "scripts" / arquivo) != esperado:
            raise ValueError(f"O código mudou após o treinamento: {arquivo}.")
    versoes = {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
               "numpy": np.__version__, "pandas": pd.__version__,
               "scipy": scipy.__version__, "joblib": joblib.__version__}
    if contexto["versoes"] != versoes:
        raise ValueError("Use o ambiente de versões registrado no treinamento.")


def selecionar_candidato(busca):
    valores = busca[[f"f1_macro_dobra_{i}" for i in range(1, 4)]].to_numpy(float)
    medias = busca["media_validacao_f1_macro"].to_numpy(float)
    desvios = busca["desvio_padrao_validacao_f1_macro"].to_numpy(float)
    if len(busca) == 0 or not np.isfinite(valores).all() or not np.isfinite(medias).all():
        raise ValueError("Há escores ausentes ou não finitos na busca.")
    if ((valores < 0) | (valores > 1)).any():
        raise ValueError("F1 deve estar entre zero e um.")
    np.testing.assert_allclose(medias, valores.mean(axis=1), rtol=0, atol=1e-12)
    np.testing.assert_allclose(desvios, valores.std(axis=1, ddof=0), rtol=0, atol=1e-12)
    return int(np.argmax(medias))


def parametros_da_linha(metodo, linha):
    if metodo == "knn":
        return {"classificador__n_neighbors": int(linha["k"])}
    parametros = {"classificador__C": float(linha["C"])}
    if metodo == "svm_rbf":
        gamma = linha["gamma"]
        parametros["classificador__gamma"] = "scale" if gamma == "scale" else float(gamma)
    return parametros


def medidas_da_matriz(linha):
    contagens = np.array([linha[c] for c in ["vn", "fp", "fn", "vp"]], dtype=float)
    if not np.isfinite(contagens).all() or (contagens < 0).any() or (contagens != contagens.astype(int)).any():
        raise ValueError("Contagens inválidas na matriz de confusão.")
    vn, fp, fn, vp = contagens
    if contagens.sum() == 0:
        raise ValueError("Matriz de confusão vazia.")
    def razao(a, b):
        return float(a / b) if b else 0.0
    medidas = {"acuracia": razao(vn + vp, contagens.sum()),
               "precisao_0": razao(vn, vn + fn), "revocacao_0": razao(vn, vn + fp),
               "f1_0": razao(2 * vn, 2 * vn + fp + fn),
               "precisao_1": razao(vp, vp + fp), "revocacao_1": razao(vp, vp + fn),
               "f1_1": razao(2 * vp, 2 * vp + fp + fn)}
    medidas["f1_macro"] = (medidas["f1_0"] + medidas["f1_1"]) / 2
    for campo, valor in medidas.items():
        np.testing.assert_allclose(linha[campo], valor, rtol=0, atol=1e-12)
    return medidas


def conferir_dobras(dobras, metodo, candidato, treino):
    mascara = np.ones(len(dobras), dtype=bool)
    campos = ["k"] if metodo == "knn" else ["C"]
    if metodo == "svm_rbf":
        campos.append("gamma")
    for campo in campos:
        mascara &= dobras[campo].astype(str).eq(str(candidato[campo])).to_numpy()
    selecionadas = dobras.loc[mascara & dobras["avaliacao"].eq("validacao")].sort_values("rodada")
    if selecionadas["rodada"].tolist() != [1, 2, 3]:
        raise ValueError("Faltam as três validações da configuração selecionada.")
    for (_, linha), (ajuste, validacao) in zip(selecionadas.iterrows(), treino["cv"]):
        y = treino["y"].iloc[validacao].to_numpy()
        if (linha["n_ajuste"] != len(ajuste) or linha["n_avaliacao"] != len(validacao)
                or linha["vn"] + linha["fp"] != (y == 0).sum()
                or linha["fn"] + linha["vp"] != (y == 1).sum()):
            raise ValueError("As contagens não correspondem às divisões preservadas.")
        medidas_da_matriz(linha)
        np.testing.assert_allclose(linha["f1_macro"], candidato[f"f1_macro_dobra_{int(linha['rodada'])}"], rtol=0, atol=1e-12)
    for campo in METRICAS:
        np.testing.assert_allclose(selecionadas[campo].mean(), candidato[f"media_validacao_{campo}"], rtol=0, atol=1e-12)


def carregar_resultado(base, metodo, treino, procedencia, referencia_sha, entradas):
    pasta = PROJETO / "results" / metodo
    if metodo != "regressao_logistica":
        pasta /= base
    final = conferir_manifesto(pasta, "metadados.json", entradas)
    contexto = final if metodo == "regressao_logistica" else final["contexto"]
    conferir_contexto(contexto, procedencia, referencia_sha)
    if metodo == "regressao_logistica":
        info = final["bases"][base]
        indice = info["indice_melhor_configuracao"]
        parametros = {"classificador__C": info["C_selecionado"]}
        modelo = pasta / f"modelo_{base}.joblib"
        busca = ler_csv(pasta / f"busca_{base}.csv")
        dobras = ler_csv(pasta / f"dobras_{base}.csv")
    else:
        busca_meta = conferir_manifesto(pasta, "metadados_busca.json", entradas)
        modelo_meta = conferir_manifesto(pasta, "metadados_modelo.json", entradas)
        vinculo = {"metadados_busca_sha256": assinatura(pasta / "metadados_busca.json")}
        if (final.get("concluido") is not True or final["avaliacao_teste_realizada"] is not False
                or busca_meta["contexto"] != contexto or modelo_meta["contexto"] != contexto
                or modelo_meta["vinculos"] != vinculo
                or final["vinculos"] != {**vinculo, "metadados_modelo_sha256": assinatura(pasta / "metadados_modelo.json")}
                or modelo_meta["observacoes_reajuste"] != len(treino["y"])
                or modelo_meta["entradas"] != treino["X"].columns.tolist()):
            raise ValueError("As etapas salvas não pertencem à mesma execução concluída.")
        indice, parametros = busca_meta["indice_selecionado"], busca_meta["parametros_selecionados"]
        modelo = pasta / "modelo.joblib"
        busca, dobras = ler_csv(pasta / "busca.csv"), ler_csv(pasta / "dobras.csv")
    if indice != selecionar_candidato(busca):
        raise ValueError("O candidato selecionado não maximiza o F1 macro médio de validação.")
    candidato = busca.iloc[indice]
    if parametros_da_linha(metodo, candidato) != parametros or not busca["base"].eq(base).all():
        raise ValueError("Os parâmetros ou a base da busca não correspondem à seleção.")
    conferir_dobras(dobras, metodo, candidato, treino)
    resumo = ler_csv(pasta / "resumo.csv").set_index("base").loc[base]
    metricas = ler_csv(pasta / "metricas_treino.csv").set_index("base").loc[base]
    medidas_da_matriz(metricas)
    if metricas["vn"] + metricas["fp"] != treino["y"].eq(0).sum() or metricas["fn"] + metricas["vp"] != treino["y"].eq(1).sum():
        raise ValueError("As contagens de treino não correspondem ao treino completo.")
    for campo, esperado in [("f1_macro_validacao", candidato["media_validacao_f1_macro"]),
                             ("desvio_padrao_validacao_ddof_0", candidato["desvio_padrao_validacao_f1_macro"]),
                             ("f1_macro_treino_completo", metricas["f1_macro"]),
                             ("acuracia_treino_completo", metricas["acuracia"])]:
        np.testing.assert_allclose(resumo[campo], esperado, rtol=0, atol=1e-12)
    simples = {chave.removeprefix("classificador__"): valor for chave, valor in parametros.items()}
    return {"base": base, "metodo": metodo, "parametros": json.dumps(simples, ensure_ascii=False, sort_keys=True),
            "n_treino": len(treino["y"]), "entradas": treino["X"].shape[1],
            **{f"f1_macro_dobra_{i}": candidato[f"f1_macro_dobra_{i}"] for i in range(1, 4)},
            **{f"media_validacao_{campo}": candidato[f"media_validacao_{campo}"] for campo in METRICAS},
            "desvio_padrao_validacao_ddof_0": candidato["desvio_padrao_validacao_f1_macro"],
            "f1_macro_treino_completo": metricas["f1_macro"], "acuracia_treino_completo": metricas["acuracia"],
            "modelo": str(modelo.relative_to(PROJETO)), "modelo_sha256": assinatura(modelo)}


def ordenar_resultados(linhas):
    linhas = sorted(linhas, key=lambda x: (BASES.index(x["base"]), -x["media_validacao_f1_macro"], METODOS.index(x["metodo"])))
    tabela = pd.DataFrame(linhas)
    if any(set(tabela.loc[tabela["base"].eq(base), "metodo"]) != set(METODOS) or tabela["base"].eq(base).sum() != 4 for base in BASES):
        raise ValueError("São necessários os quatro métodos em cada uma das duas bases.")
    tabela.insert(2, "ordem_validacao", tabela.groupby("base", sort=False).cumcount() + 1)
    return tabela


def executar(saida):
    protegidas = [PROJETO / "data", PROJETO / "results/divisoes", PROJETO / "results/referencia"]
    protegidas += [PROJETO / "results" / metodo for metodo in METODOS]
    if saida == (PROJETO / "results").resolve() or any(saida.is_relative_to(p.resolve()) for p in protegidas):
        raise ValueError("Escolha uma pasta exclusiva fora dos dados e resultados de origem.")
    if saida.exists() and (not saida.is_dir() or any(saida.iterdir())):
        raise ValueError("A pasta de saída deve ser nova ou vazia. Preserve os resultados existentes; use --saida para outro destino.")
    print("Conferindo dados, divisões, referência e os oito resultados concluídos...", flush=True)
    treinos, procedencia = carregar_treinos()
    referencia, referencia_sha = carregar_referencia(procedencia)
    entradas, linhas = {}, []
    for base in BASES:
        for metodo in METODOS:
            linha = carregar_resultado(base, metodo, treinos[base], procedencia, referencia_sha, entradas)
            linha["f1_macro_referencia_validacao"] = float(referencia.loc[base, "f1_macro"])
            linhas.append(linha)
    tabela = ordenar_resultados(linhas)
    comparacoes = {}
    for base in BASES:
        melhores = tabela.loc[tabela["base"].eq(base)].head(2)
        comparacoes[base] = {"metodo_a": melhores.iloc[0]["metodo"], "metodo_b": melhores.iloc[1]["metodo"],
                             "diferenca_planejada": "F1 macro de A menos F1 macro de B"}
    selecao = {"formato": 1, "criterio": "maior media de F1 macro nas tres validacoes salvas",
               "desempate_entre_metodos": METODOS, "avaliacao_teste_realizada": False,
               "comparacoes": comparacoes,
               "modelos": tabela[["base", "metodo", "parametros", "modelo", "modelo_sha256"]].to_dict(orient="records")}
    saida.mkdir(parents=True, exist_ok=True)
    tabela.to_csv(saida / "resumo_validacao.csv", index=False, mode="x")
    def salvar_json(nome, objeto):
        with (saida / nome).open("x", encoding="utf-8") as arquivo:
            json.dump(objeto, arquivo, ensure_ascii=False, indent=2)
            arquivo.write("\n")
    salvar_json("comparacoes_planejadas.json", selecao)
    salvar_json("metadados.json", {"formato": 1, **procedencia, "referencia_metadados_sha256": referencia_sha,
        "avaliacao_teste_realizada": False, "ajustes_ou_previsoes_executados": False,
        "entradas_sha256": entradas,
        "codigo_sha256": {nome: assinatura(PROJETO / "scripts" / nome) for nome in ["consolidar_validacao.py", "dados_experimento.py", "treinar_regressao_logistica.py", "preparar_divisoes.py"]},
        "artefatos_sha256": {nome: assinatura(saida / nome) for nome in ["resumo_validacao.csv", "comparacoes_planejadas.json"]}})
    for base in BASES:
        print(f"\nBase: {base}")
        parte = tabela.loc[tabela["base"].eq(base)].copy()
        parte["metodo"] = parte["metodo"].map(ROTULOS)
        print(parte[["metodo", "parametros", "media_validacao_f1_macro", "desvio_padrao_validacao_ddof_0", "media_validacao_f1_1", "media_validacao_revocacao_1", "f1_macro_treino_completo"]].to_string(index=False, float_format="%.6f"))
        dupla = comparacoes[base]
        print(f"Comparação registrada: {ROTULOS[dupla['metodo_a']]} (A) e {ROTULOS[dupla['metodo_b']]} (B).")
    print(f"\nConsolidação salva em: {saida}")
    print("A ordenação usa validação; não demonstra significância estatística.")
    print("Nenhum modelo foi ajustado, recarregado ou consultado. Nenhuma previsão ou métrica de teste foi calculada.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saida", type=Path, default=PROJETO / "results/selecao_validacao", help="Pasta nova ou vazia.")
    args = parser.parse_args()
    try:
        executar(args.saida.resolve())
    except (OSError, ValueError, KeyError, TypeError, AssertionError) as erro:
        print(f"Não foi possível consolidar: {erro}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

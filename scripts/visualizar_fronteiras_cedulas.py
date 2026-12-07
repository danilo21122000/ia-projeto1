"""Desenha fatias dos quatro classificadores preservados das cédulas."""

import argparse
from pathlib import Path
import sys
from time import perf_counter

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from sklearn import config_context
from threadpoolctl import threadpool_limits

from avaliar_teste import (
    FONTES as FONTES_AVALIACAO, PROJETO, ROTULOS, assinatura,
    conferir_hashes, conferir_modelo, ler_csv, ler_json,
    preparar_avaliacao, salvar_json,
)


ENTRADAS = ["variance", "skewness", "curtosis", "entropy"]
EIXOS = ["variance", "skewness"]
METODOS = ["regressao_logistica", "svm_linear", "svm_rbf", "knn"]
PONTOS_POR_EIXO = 201
MARGEM = 0.05
LOTE = 512
CORES_FUNDO = ["#E8F0F8", "#FFF0E6"]
CORES_PONTOS = ["#286593", "#BF5A20"]


def montar_fatia(X, pontos_por_eixo=PONTOS_POR_EIXO):
    """Define todas as consultas usando exclusivamente as entradas de treino."""
    if (X.columns.tolist() != ENTRADAS or X.empty
            or not np.isfinite(X.to_numpy()).all() or pontos_por_eixo < 2):
        raise ValueError("São necessárias as quatro entradas finitas na ordem original.")
    fixos = {nome: float(X[nome].median()) for nome in ENTRADAS if nome not in EIXOS}
    limites, minimos, maximos = {}, {}, {}
    for nome in EIXOS:
        minimo, maximo = float(X[nome].min()), float(X[nome].max())
        if minimo >= maximo:
            raise ValueError("As entradas dos eixos precisam variar no treino.")
        margem = MARGEM * (maximo - minimo)
        limites[nome] = [minimo - margem, maximo + margem]
        minimos[nome], maximos[nome] = minimo, maximo
    xx, yy = np.meshgrid(*[np.linspace(*limites[nome], pontos_por_eixo) for nome in EIXOS])
    grade = pd.DataFrame({nome: np.full(xx.size, fixos[nome]) for nome in fixos})
    grade[EIXOS[0]], grade[EIXOS[1]] = xx.ravel(), yy.ravel()
    grade = grade[ENTRADAS]
    parametros = {"entradas": ENTRADAS, "eixos": EIXOS,
        "escolha_eixos": "duas primeiras entradas na ordem original; sem busca de desempenho",
        "fixos": fixos, "regra_fixos": "mediana de cada entrada oculta no treino completo",
        "minimos_eixos_treino": minimos, "maximos_eixos_treino": maximos,
        "limites_eixos": limites, "margem_fracao_amplitude_treino": MARGEM,
        "pontos_por_eixo": pontos_por_eixo, "n_consultas": len(grade),
        "ordem_grade": "meshgrid xy; linhas com skewness constante; variance varia primeiro",
        "escala_consultas": "valores originais; Pipeline aplica a escala preservada",
        "fronteira": "pontuacao zero na logistica/SVM; transicao de rotulos no KNN; interpolacao na grade",
        "limites_inferencia": "combinacoes artificiais podem nao ocorrer nos dados; fatia nao resume todas as entradas"}
    return grade, parametros


def reunir_pontos(treino, teste, parametros):
    partes = []
    for conjunto, dados in [("treino", treino), ("teste", teste)]:
        parte = dados["X"].copy()
        parte.insert(0, "classe_real", dados["y"].to_numpy())
        parte.insert(0, "conjunto", conjunto)
        parte.insert(0, "perfil", dados["perfis"])
        parte.insert(0, "indice_linha", dados["indices_originais"])
        partes.append(parte)
    pontos = pd.concat(partes, ignore_index=True).sort_values("indice_linha").reset_index(drop=True)
    np.testing.assert_array_equal(pontos["indice_linha"], np.arange(len(pontos)))
    for nome in EIXOS:
        if not pontos[nome].between(*parametros["limites_eixos"][nome]).all():
            raise ValueError("Os limites definidos pelo treino não abrangem todos os pontos projetados.")
    return pontos


def preparar_visualizacao():
    avaliacao, treino, teste = preparar_avaliacao("cedulas")
    pasta = PROJETO / "results/teste/cedulas"
    if ler_json(pasta / "protocolo_avaliacao.json") != avaliacao:
        raise ValueError("O protocolo não corresponde à avaliação preservada.")
    final = ler_json(pasta / "metadados.json")
    if (final["protocolo_sha256"] != assinatura(pasta / "protocolo_avaliacao.json")
            or final["avaliacao_teste_realizada"] is not True or final["novos_ajustes"] is not False):
        raise ValueError("Falta uma avaliação de teste concluída e preservada.")
    conferir_hashes(pasta, final["avaliacoes_sha256"])
    conferir_hashes(pasta, final["artefatos_sha256"])
    grade, parametros = montar_fatia(treino["X"])
    pontos = reunir_pontos(treino, teste, parametros)
    registros = {r["metodo"]: r for r in avaliacao["modelos"]}
    if set(registros) != set(METODOS):
        raise ValueError("Faltam os quatro modelos preservados.")
    fontes = ["visualizar_fronteiras_cedulas.py", *FONTES_AVALIACAO]
    contexto = {"formato": 1, "base": "cedulas", "parametros_fatia": parametros,
        "n_treino": len(treino["X"]), "n_teste": len(teste["X"]), "n_pontos": len(pontos),
        "modelos": [registros[m] for m in METODOS],
        "dados_sha256": avaliacao["dados_sha256"], "divisoes_sha256": avaliacao["divisoes_sha256"],
        "selecao_metadados_sha256": avaliacao["selecao_metadados_sha256"],
        "avaliacao_protocolo_sha256": assinatura(pasta / "protocolo_avaliacao.json"),
        "avaliacao_metadados_sha256": assinatura(pasta / "metadados.json"),
        "lote_consultas": LOTE, "threads_numericas": 1, "novos_ajustes": False,
        "novas_metricas_de_teste": False, "rotulos": {"0": "genuina", "1": "falsa"},
        "codigo_sha256": {nome: assinatura(PROJETO / "scripts" / nome) for nome in fontes},
        "versoes": {**avaliacao["versoes"], "matplotlib": matplotlib.__version__}}
    return contexto, treino, pontos, grade


def prever_grade(modelo, grade):
    previstas = []
    with threadpool_limits(limits=1), config_context(working_memory=128):
        for numero, inicio in enumerate(range(0, len(grade), LOTE), start=1):
            fim = min(inicio + LOTE, len(grade))
            previstas.append(modelo.predict(grade.iloc[inicio:fim]))
            if numero % 20 == 0 or fim == len(grade):
                print(f"  Consultas da grade: {fim} de {len(grade)}.", flush=True)
    previstas = np.concatenate(previstas)
    if previstas.shape != (len(grade),) or not np.isin(previstas, [0, 1]).all():
        raise ValueError("As consultas não produziram um rótulo binário por linha.")
    return previstas


def pontuar_grade(modelo, grade):
    """Obtém pontuações para desenhar a fronteira zero, sem convertê-las em probabilidades."""
    with threadpool_limits(limits=1), config_context(working_memory=128):
        pontuacoes = np.concatenate([modelo.decision_function(grade.iloc[inicio:inicio + LOTE])
                                    for inicio in range(0, len(grade), LOTE)])
    if pontuacoes.shape != (len(grade),) or not np.isfinite(pontuacoes).all():
        raise ValueError("São necessárias pontuações binárias finitas para a fronteira.")
    return pontuacoes


def desenhar(saida, contexto, pontos, grade):
    fatia = contexto["parametros_fatia"]
    tamanho = fatia["pontos_por_eixo"]
    xx, yy = [grade[nome].to_numpy().reshape(tamanho, tamanho) for nome in EIXOS]
    fig, eixos = plt.subplots(2, 2, figsize=(12, 10.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.24, top=0.85, wspace=0.12, hspace=0.28)
    fig.suptitle("Bank Note Authentication - fatias dos modelos completos", fontsize=15, y=0.99)
    fixos = fatia["fixos"]
    fig.text(0.5, 0.952, f"Fixos nas medianas do treino: curtosis = {fixos['curtosis']:.6g}; entropy = {fixos['entropy']:.6g}", ha="center", fontsize=11)
    fig.text(0.5, 0.921, f"Mesmos eixos e mesma fatia nos quatro painéis; todas as {len(pontos):,} observações projetadas".replace(",", "."), ha="center", fontsize=10)
    for eixo, registro in zip(eixos.flat, contexto["modelos"]):
        metodo = registro["metodo"]
        if metodo == "knn":
            z = grade[f"previsao_{metodo}"].to_numpy().reshape(tamanho, tamanho)
            eixo.contourf(xx, yy, z, levels=[-0.5, 0.5, 1.5], colors=CORES_FUNDO)
            if z.min() != z.max():
                eixo.contour(xx, yy, z, levels=[0.5], colors=["#222222"], linewidths=1.1)
        else:
            z = grade[f"pontuacao_{metodo}"].to_numpy().reshape(tamanho, tamanho)
            amplitude = float(np.abs(z).max()) + 1
            eixo.contourf(xx, yy, z, levels=[-amplitude, 0, amplitude], colors=CORES_FUNDO)
            if z.min() < 0 < z.max():
                eixo.contour(xx, yy, z, levels=[0], colors=["#222222"], linewidths=1.1)
        for classe in [0, 1]:
            for conjunto, marcador, area in [("treino", "o", 12), ("teste", "^", 27)]:
                parte = pontos.loc[pontos["classe_real"].eq(classe) & pontos["conjunto"].eq(conjunto)]
                eixo.scatter(parte[EIXOS[0]], parte[EIXOS[1]], marker=marcador, s=area,
                    facecolors=CORES_PONTOS[classe] if conjunto == "treino" else "none",
                    edgecolors="white" if conjunto == "treino" else CORES_PONTOS[classe],
                    linewidths=0.35 if conjunto == "treino" else 0.8, alpha=0.75, rasterized=True)
        eixo.set_title(f"{ROTULOS[metodo]}\n{registro['parametros']}", fontsize=10, pad=8)
        eixo.set_xlim(*fatia["limites_eixos"][EIXOS[0]])
        eixo.set_ylim(*fatia["limites_eixos"][EIXOS[1]])
        eixo.spines[["top", "right"]].set_visible(False)
    for eixo in eixos[-1]:
        eixo.set_xlabel("variance (valor original)")
    for eixo in eixos[:, 0]:
        eixo.set_ylabel("skewness (valor original)")
    fig.legend(handles=[
        Patch(facecolor=CORES_FUNDO[0], edgecolor=CORES_PONTOS[0], label="Fundo: classe prevista 0"),
        Patch(facecolor=CORES_FUNDO[1], edgecolor=CORES_PONTOS[1], label="Fundo: classe prevista 1"),
        Line2D([], [], color="#222222", label="Fronteira aproximada pela grade"),
        Line2D([], [], marker="o", linestyle="none", color=CORES_PONTOS[0], label="Rótulo real 0: genuína"),
        Line2D([], [], marker="o", linestyle="none", color=CORES_PONTOS[1], label="Rótulo real 1: falsa"),
        Line2D([], [], marker="o", linestyle="none", color="#555555", label=f"Treino: {contexto['n_treino']} círculos"),
        Line2D([], [], marker="^", linestyle="none", markerfacecolor="none", color="#555555", label=f"Teste: {contexto['n_teste']} triângulos"),
    ], loc="lower center", bbox_to_anchor=(0.5, 0.078), ncol=3, frameon=False, fontsize=9)
    fig.text(0.5, 0.045, "Os pontos mantêm seus rótulos reais; as entradas ocultas podem diferir dos valores fixados.", ha="center", fontsize=10)
    fig.text(0.5, 0.018, "A posição de um ponto sobre a cor da fatia não identifica, por si só, acerto ou erro do modelo completo.", ha="center", fontsize=9)
    fig.savefig(saida / "fronteiras.png", dpi=180, facecolor="white")
    fig.savefig(saida / "fronteiras.pdf", dpi=200)
    plt.close(fig)


def executar(saida):
    protegidas = [PROJETO / p for p in ["data", "scripts", "tests", "estudo"]]
    protegidas += [PROJETO / "results" / p for p in ["divisoes", "referencia", "selecao_validacao", "teste", "bootstrap", "piloto_svm", "figuras", *METODOS]]
    if saida in [PROJETO.resolve(), (PROJETO / "results").resolve()] or any(saida.is_relative_to(p.resolve()) for p in protegidas):
        raise ValueError("Escolha uma pasta exclusiva, fora dos dados, fontes e resultados anteriores.")
    print("Conferindo dados, divisões, seleção e modelos preservados...", flush=True)
    contexto, treino, pontos, grade = preparar_visualizacao()
    final = saida / "metadados.json"
    if final.exists():
        meta = ler_json(final)
        if (meta["contexto"] != contexto or meta["concluido"] is not True
                or meta["novos_ajustes"] is not False or meta["novas_metricas_de_teste"] is not False):
            raise ValueError("A pasta pertence a outra fatia, código ou conjunto de modelos.")
        conferir_hashes(saida, meta["artefatos_sha256"])
        print("Figuras concluídas já conferidas; sem repetir consultas ou carregar modelos.")
        return
    if saida.exists() and (not saida.is_dir() or any(saida.iterdir())):
        raise ValueError("A saída deve ser nova ou vazia. Preserve arquivos parciais para conferência.")
    fatia = contexto["parametros_fatia"]
    print(f"Base: cedulas | treino: {contexto['n_treino']} | teste: {contexto['n_teste']}.")
    print("Eixos: variance e skewness; primeiras duas entradas na ordem original.")
    print(f"Entradas fixas nas medianas do treino: {fatia['fixos']}.")
    print(f"Grade: {fatia['pontos_por_eixo']} por {fatia['pontos_por_eixo']} = {len(grade)} consultas artificiais por modelo.")
    print("Limites dos eixos: mínimo/máximo do treino, com margem de 5% da amplitude.")
    print("Todas as observações cabem nos limites; nenhum ponto foi excluído.")
    print("Pipeline preservado: quatro entradas por consulta, escala aprendida no treino, nenhum novo fit.", flush=True)
    tempos = {}
    for registro in contexto["modelos"]:
        metodo = registro["metodo"]
        caminho = PROJETO / registro["modelo"]
        if not caminho.resolve().is_relative_to(PROJETO.resolve()) or assinatura(caminho) != registro["modelo_sha256"]:
            raise ValueError("Um modelo mudou após a seleção.")
        modelo = joblib.load(caminho)
        conferir_modelo(modelo, registro, treino)
        print(f"\nConsultando {ROTULOS[metodo]}: {registro['parametros']}", flush=True)
        inicio = perf_counter()
        grade[f"previsao_{metodo}"] = prever_grade(modelo, grade[ENTRADAS])
        if metodo != "knn":
            grade[f"pontuacao_{metodo}"] = pontuar_grade(modelo, grade[ENTRADAS])
        tempos[metodo] = perf_counter() - inicio
        if assinatura(caminho) != registro["modelo_sha256"]:
            raise ValueError("O arquivo de modelo foi alterado durante as consultas.")
        print(f"  Consultas concluídas em {tempos[metodo]:.3f} s.", flush=True)
        del modelo
    saida.mkdir(parents=True, exist_ok=True)
    grade.insert(0, "indice_consulta", np.arange(len(grade)))
    grade.to_csv(saida / "grade_e_previsoes.csv", index=False, mode="x")
    pontos.to_csv(saida / "pontos_projetados.csv", index=False, mode="x")
    desenhar(saida, contexto, pontos, grade)
    arquivos = ["grade_e_previsoes.csv", "pontos_projetados.csv", "fronteiras.png", "fronteiras.pdf"]
    salvar_json(final, {"contexto": contexto, "concluido": True, "novos_ajustes": False,
        "novas_metricas_de_teste": False, "tempos_consultas_segundos": tempos,
        "artefatos_sha256": {nome: assinatura(saida / nome) for nome in arquivos}})
    print(f"\nFiguras e consultas salvas em: {saida}")
    print(f"Todos os {len(pontos)} pontos preservados; cores dos pontos = rótulos reais; círculos = treino; triângulos = teste.")
    print("Fundo = classe prevista na fatia; linha preta = fronteira aproximada pela grade.")
    print("Pontos são projeções: suas outras entradas podem diferir dos valores fixados.")
    print("Nenhum modelo ou padronizador foi reajustado. Resultados de treino, validação, teste e bootstrap preservados.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saida", type=Path, help="Pasta exclusiva; padrão: results/fronteiras/cedulas.")
    args = parser.parse_args()
    try:
        executar((args.saida or PROJETO / "results/fronteiras/cedulas").resolve())
    except (OSError, ValueError, KeyError, TypeError, AssertionError) as erro:
        print(f"Não foi possível concluir a figura: {erro}", flush=True)
        return 1
    except KeyboardInterrupt:
        print("\nExecução interrompida. Entradas preservadas; confira possíveis arquivos parciais antes de repetir.", flush=True)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())

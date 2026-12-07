"""Desenha fatias BMI/GenHlth dos quatro classificadores preservados do CDC."""

import argparse
from pathlib import Path
import shutil
import sys
from time import perf_counter

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from avaliar_teste import (
    FONTES as FONTES_AVALIACAO, PROJETO, ROTULOS, assinatura,
    conferir_hashes, conferir_modelo, ler_json, preparar_avaliacao, salvar_json,
)
from visualizar_fronteiras_cdc import ENTRADAS, conferir_entradas
from visualizar_fronteiras_cedulas import (
    CORES_FUNDO, CORES_PONTOS, METODOS, pontuar_grade, prever_grade,
)


EIXOS = ["BMI", "GenHlth"]
CATEGORIAS = {1: "Excelente", 2: "Muito boa", 3: "Boa", 4: "Regular", 5: "Ruim"}
DESLOCAMENTO_VISUAL = 0.11
PADRAO = PROJETO / "results/fronteiras/cdc_bmi_genhlth"
ARQUIVOS = ["grade_e_previsoes.csv", "contagens_projecoes.csv", "valores_fixos.csv",
            "fronteiras.png", "fronteiras.pdf"]


def montar_fatia(X):
    conferir_entradas(X)
    fixos = {nome: float(X[nome].median()) for nome in ENTRADAS if nome not in EIXOS}
    bmi = np.arange(int(X["BMI"].min()), int(X["BMI"].max()) + 1)
    categorias = np.array(sorted(CATEGORIAS))
    if len(bmi) < 2 or set(X["GenHlth"].unique()) != set(categorias):
        raise ValueError("O treino precisa conter variação de BMI e as cinco categorias GenHlth.")
    xx, yy = np.meshgrid(bmi, categorias)
    grade = pd.DataFrame({nome: np.full(xx.size, valor) for nome, valor in fixos.items()})
    grade["BMI"], grade["GenHlth"] = xx.ravel(), yy.ravel()
    grade = grade[ENTRADAS]
    conferir_entradas(grade)
    compativeis = X[list(fixos)].eq(pd.Series(fixos)).all(axis=1)
    parametros = {
        "entradas": ENTRADAS, "eixos": EIXOS,
        "escolha_eixos": "BMI e saude geral autorreferida; visualizacao complementar dos modelos preservados",
        "fixos": fixos, "regra_fixos": "medianas individuais exclusivamente do treino completo",
        "categorias_GenHlth": {str(k): v for k, v in CATEGORIAS.items()},
        "referencia_categorias": "https://www.cdc.gov/brfss/annual_data/2015/pdf/CODEBOOK15_LLCP.pdf#page=13",
        "valores_eixos": {"BMI": bmi.tolist(), "GenHlth": categorias.tolist()},
        "n_consultas": len(grade), "dimensoes_grade": [len(categorias), len(bmi)],
        "limites_consultas": {"BMI": [int(bmi[0]), int(bmi[-1])], "GenHlth": [1, 5]},
        "limites_figura": {"BMI": [float(bmi[0] - .5), float(bmi[-1] + .5)], "GenHlth": [.5, 5.5]},
        "linhas_treino_compativeis_19_fixos": int(compativeis.sum()),
        "consultas": "21 entradas originais; BMI inteiro; GenHlth somente 1,2,3,4,5",
        "fundo": "classe prevista por celula; faixa representa uma categoria GenHlth",
        "limites_decisao": "transicoes entre BMI inteiros dentro da mesma categoria; sem interpolacao entre categorias",
        "projecoes": "todas as observacoes agrupadas por BMI, GenHlth e classe real; nenhuma excluida",
        "area_simbolos_pontos_quadrados": "6 + 6*log10(n_da_classe_na_posicao)",
        "deslocamento_visual_GenHlth": {"classe_0": -DESLOCAMENTO_VISUAL, "classe_1": DESLOCAMENTO_VISUAL},
        "limitacoes": "fatia condicional; pontos projetados podem ter outras 19 entradas diferentes; posicao no fundo nao identifica erro real",
    }
    return grade, parametros


def reunir_contagens(treino, teste, parametros):
    partes = []
    for conjunto, dados in [("treino", treino), ("teste", teste)]:
        parte = dados["X"][EIXOS].copy()
        parte["classe_real"] = dados["y"].to_numpy()
        parte["indice_linha"] = dados["indices_originais"]
        parte["conjunto"] = conjunto
        partes.append(parte)
    pontos = pd.concat(partes, ignore_index=True)
    np.testing.assert_array_equal(np.sort(pontos["indice_linha"]), np.arange(len(pontos)))
    for nome in EIXOS:
        if not pontos[nome].between(*parametros["limites_consultas"][nome]).all():
            raise ValueError("Os limites de treino não abrangem todas as projeções.")
    trabalho = pontos.assign(n_treino=pontos["conjunto"].eq("treino").astype(int),
                             n_teste=pontos["conjunto"].eq("teste").astype(int))
    contagens = trabalho.groupby([*EIXOS, "classe_real"], sort=True).agg(
        n_observacoes=("indice_linha", "size"), n_treino=("n_treino", "sum"),
        n_teste=("n_teste", "sum")).reset_index()
    np.testing.assert_array_equal(contagens["n_treino"] + contagens["n_teste"], contagens["n_observacoes"])
    assert int(contagens["n_observacoes"].sum()) == len(pontos)
    for classe in [0, 1]:
        assert int(contagens.loc[contagens["classe_real"].eq(classe), "n_observacoes"].sum()) == int(pontos["classe_real"].eq(classe).sum())
    return contagens


def preparar_visualizacao():
    avaliacao, treino, teste = preparar_avaliacao("cdc")
    pasta = PROJETO / "results/teste/cdc"
    if ler_json(pasta / "protocolo_avaliacao.json") != avaliacao:
        raise ValueError("O protocolo difere da avaliação preservada.")
    final = ler_json(pasta / "metadados.json")
    if (final["protocolo_sha256"] != assinatura(pasta / "protocolo_avaliacao.json")
            or final["avaliacao_teste_realizada"] is not True or final["novos_ajustes"] is not False):
        raise ValueError("Falta uma avaliação de teste concluída e preservada.")
    conferir_hashes(pasta, final["avaliacoes_sha256"])
    conferir_hashes(pasta, final["artefatos_sha256"])
    grade, parametros = montar_fatia(treino["X"])
    contagens = reunir_contagens(treino, teste, parametros)
    registros = {r["metodo"]: r for r in avaliacao["modelos"]}
    if set(registros) != set(METODOS):
        raise ValueError("Faltam os quatro classificadores preservados.")
    fontes = [Path(__file__).name, "visualizar_fronteiras_cdc.py",
              "visualizar_fronteiras_cedulas.py", *FONTES_AVALIACAO]
    contexto = {"formato": 1, "base": "cdc", "parametros_fatia": parametros,
        "n_treino": len(treino["X"]), "n_teste": len(teste["X"]),
        "n_observacoes": int(contagens["n_observacoes"].sum()),
        "modelos": [registros[m] for m in METODOS],
        "dados_sha256": avaliacao["dados_sha256"], "divisoes_sha256": avaliacao["divisoes_sha256"],
        "selecao_metadados_sha256": avaliacao["selecao_metadados_sha256"],
        "avaliacao_metadados_sha256": assinatura(pasta / "metadados.json"),
        "codigo_sha256": {nome: assinatura(PROJETO / "scripts" / nome) for nome in fontes},
        "versoes": {**avaliacao["versoes"], "matplotlib": matplotlib.__version__},
        "lote_consultas": 512, "threads_numericas": 1,
        "novos_ajustes": False, "novas_metricas_de_teste": False}
    return contexto, treino, contagens, grade


def areas_simbolos(contagens):
    return 6 + 6 * np.log10(np.asarray(contagens, dtype=float))


def limites_por_categoria(grade, metodo, categorias):
    limites = []
    for categoria in categorias:
        parte = grade.loc[grade["GenHlth"].eq(categoria)].sort_values("BMI")
        xs = parte["BMI"].to_numpy()
        rotulos = parte[f"previsao_{metodo}"].to_numpy()
        for i in np.flatnonzero(rotulos[:-1] != rotulos[1:]):
            x = (xs[i] + xs[i + 1]) / 2
            limites.append((float(x), float(categoria)))
    return limites


def desenhar(saida, contexto, contagens, grade):
    fatia = contexto["parametros_fatia"]
    xs = np.asarray(fatia["valores_eixos"]["BMI"])
    ys = np.asarray(fatia["valores_eixos"]["GenHlth"])
    bordas_x = np.r_[xs - .5, xs[-1] + .5]
    bordas_y = np.r_[ys - .5, ys[-1] + .5]
    cmap = ListedColormap(CORES_FUNDO)
    norm = BoundaryNorm([-.5, .5, 1.5], cmap.N)
    fig, eixos = plt.subplots(2, 2, figsize=(12.6, 8.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=.14, right=.98, bottom=.24, top=.82, wspace=.14, hspace=.35)
    fig.suptitle("CDC Diabetes - fatias dos modelos completos", fontsize=15, y=.975)
    fig.text(.5, .928, "BMI e GenHlth variam; outras 19 entradas nas medianas do treino", ha="center", fontsize=11)
    n = f"{contexto['n_observacoes']:,}".replace(",", ".")
    fig.text(.5, .889, f"{len(grade)} consultas válidas por modelo | {n} observações representadas nas frequências", ha="center", fontsize=10)
    for ax, registro in zip(eixos.flat, contexto["modelos"]):
        metodo = registro["metodo"]
        previstas = grade[f"previsao_{metodo}"].to_numpy().reshape(len(ys), len(xs))
        ax.pcolormesh(bordas_x, bordas_y, previstas, cmap=cmap, norm=norm,
                      shading="flat", rasterized=True, antialiased=False)
        ax.hlines(np.arange(1.5, 5), bordas_x[0], bordas_x[-1], color="#D9DDE3", linewidth=.6)
        for x, y in limites_por_categoria(grade, metodo, ys):
            ax.vlines(x, y - .5, y + .5, colors="#222222", linewidth=1.15)
        for classe, marcador in [(0, "o"), (1, "^")]:
            parte = contagens.loc[contagens["classe_real"].eq(classe)]
            deslocamento = DESLOCAMENTO_VISUAL if classe == 1 else -DESLOCAMENTO_VISUAL
            ax.scatter(parte["BMI"], parte["GenHlth"] + deslocamento,
                       s=areas_simbolos(parte["n_observacoes"]), marker=marcador,
                       facecolors="none" if classe == 0 else CORES_PONTOS[1],
                       edgecolors=CORES_PONTOS[0] if classe == 0 else "white",
                       linewidths=.55 if classe == 0 else .25, alpha=.78, zorder=3)
        parametros = registro["parametros"].replace('"', "")
        if previstas.min() == previstas.max():
            parametros += f" | somente classe {previstas.flat[0]} na grade"
        ax.set_title(f"{ROTULOS[metodo]}\n{parametros}", fontsize=10, pad=9)
        ax.set_xlim(*fatia["limites_figura"]["BMI"])
        ax.set_ylim(*fatia["limites_figura"]["GenHlth"])
        ax.set_xticks([15, 30, 45, 60, 75, 90])
        ax.set_yticks(ys, [f"{y} - {CATEGORIAS[int(y)]}" for y in ys], fontsize=9)
        ax.tick_params(axis="both", length=3)
        ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("BMI - índice de massa corporal (kg/m²)", y=.19, fontsize=11)
    fig.supylabel("GenHlth - saúde geral autorreferida", x=.018, fontsize=11)
    handles = [Patch(facecolor=CORES_FUNDO[0], edgecolor=CORES_PONTOS[0], label="Fundo: previsão 0"),
               Patch(facecolor=CORES_FUNDO[1], edgecolor=CORES_PONTOS[1], label="Fundo: previsão 1"),
               Line2D([], [], color="#222222", label="Limite entre previsões na grade"),
               Line2D([], [], marker="o", markerfacecolor="none", color=CORES_PONTOS[0], linestyle="none", label="Classe real 0"),
               Line2D([], [], marker="^", markerfacecolor=CORES_PONTOS[1], markeredgecolor="white", linestyle="none", label="Classe real 1"),
               Line2D([], [], marker="o", markerfacecolor="none", color="#555555", markersize=7, linestyle="none", label="Tamanho indica frequência (log)")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.55, .095), ncol=3, frameon=False, fontsize=9)
    fig.text(.5, .064, "Símbolos agrupados por BMI, GenHlth e classe real; deslocamento vertical apenas para leitura.", ha="center", fontsize=9)
    fig.text(.5, .033, "Pontos são projeções: suas outras entradas podem diferir dos valores fixados. A posição no fundo não identifica um erro real.", ha="center", fontsize=8.5)
    fig.savefig(saida / "fronteiras.png", dpi=220, facecolor="white")
    fig.savefig(saida / "fronteiras.pdf", dpi=220, facecolor="white", metadata={
        "Title": "CDC Diabetes: fatias BMI/GenHlth dos modelos completos",
        "Author": None, "CreationDate": None, "ModDate": None})
    plt.close(fig)


def executar(saida):
    protegidas = [PROJETO / p for p in ["data", "scripts", "tests", "estudo", "report"]]
    protegidas += [PROJETO / "results" / p for p in ["divisoes", "referencia", "selecao_validacao", "teste", "bootstrap", "piloto_svm", "figuras", "fronteiras/cdc", "fronteiras/cedulas", *METODOS]]
    if saida in [PROJETO.resolve(), (PROJETO / "results").resolve(), (PROJETO / "results/fronteiras").resolve()] or any(saida.is_relative_to(p.resolve()) for p in protegidas):
        raise ValueError("Escolha uma pasta exclusiva, fora dos resultados preservados.")
    print("Conferindo dados, divisões, seleção e modelos preservados...", flush=True)
    contexto, treino, contagens, grade = preparar_visualizacao()
    final = saida / "metadados.json"
    if final.exists():
        meta = ler_json(final)
        if meta["contexto"] != contexto or meta.get("concluido") is not True:
            raise ValueError("A saída pertence a outra execução ou outro código.")
        conferir_hashes(saida, meta["artefatos_sha256"])
        print("Figura concluída conferida; reutilizada sem carregar ou consultar modelos.")
        return
    if saida.exists() and (not saida.is_dir() or any(saida.iterdir())):
        raise ValueError("A saída deve ser nova ou vazia; preserve arquivos parciais.")
    print(f"Grade: {len(grade)} consultas; 21 entradas por consulta; nenhum novo fit.", flush=True)
    tempos = {}
    for registro in contexto["modelos"]:
        metodo = registro["metodo"]
        caminho = PROJETO / registro["modelo"]
        if assinatura(caminho) != registro["modelo_sha256"]:
            raise ValueError("Um modelo mudou após a seleção.")
        modelo = joblib.load(caminho)
        conferir_modelo(modelo, registro, treino)
        inicio = perf_counter()
        grade[f"previsao_{metodo}"] = prever_grade(modelo, grade[ENTRADAS])
        if metodo != "knn":
            grade[f"pontuacao_{metodo}"] = pontuar_grade(modelo, grade[ENTRADAS])
        tempos[metodo] = perf_counter() - inicio
        if assinatura(caminho) != registro["modelo_sha256"]:
            raise ValueError("O modelo foi alterado durante as consultas.")
        print(f"{ROTULOS[metodo]}: classes previstas {sorted(grade[f'previsao_{metodo}'].unique().tolist())}.", flush=True)
        del modelo
    saida.mkdir(parents=True, exist_ok=True)
    grade.insert(0, "indice_consulta", np.arange(len(grade)))
    grade.to_csv(saida / "grade_e_previsoes.csv", index=False, mode="x")
    contagens.to_csv(saida / "contagens_projecoes.csv", index=False, mode="x")
    pd.DataFrame([{"entrada": nome, "valor_fixo": valor} for nome, valor in contexto["parametros_fatia"]["fixos"].items()]).to_csv(saida / "valores_fixos.csv", index=False, mode="x")
    desenhar(saida, contexto, contagens, grade)
    salvar_json(final, {"contexto": contexto, "concluido": True,
        "novos_ajustes": False, "novas_metricas_de_teste": False,
        "tempos_consultas_segundos": tempos,
        "artefatos_sha256": {nome: assinatura(saida / nome) for nome in ARQUIVOS}})
    print(f"Figura e contagens salvas em: {saida}")
    print(f"Soma das frequências: {int(contagens['n_observacoes'].sum())}; todas as linhas representadas.")


def exportar_relatorio(saida):
    pasta = PROJETO / "report/figuras"
    pasta.mkdir(parents=True, exist_ok=True)
    for extensao in ["png", "pdf"]:
        origem = saida / f"fronteiras.{extensao}"
        destino = pasta / f"fronteiras_cdc_genhlth.{extensao}"
        if destino.exists() and assinatura(destino) != assinatura(origem):
            raise ValueError(f"Preserve a figura anterior antes de substituir: {destino}.")
        if not destino.exists():
            shutil.copyfile(origem, destino)
    print(f"Cópias PNG/PDF disponíveis em: {pasta}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saida", type=Path, help="Pasta exclusiva; padrão: results/fronteiras/cdc_bmi_genhlth.")
    args = parser.parse_args()
    try:
        saida = (args.saida or PADRAO).resolve()
        executar(saida)
        if args.saida is None:
            exportar_relatorio(saida)
    except (OSError, ValueError, KeyError, TypeError, AssertionError) as erro:
        print(f"Não foi possível concluir a figura: {erro}", flush=True)
        return 1
    except KeyboardInterrupt:
        print("Execução interrompida; preserve possíveis arquivos parciais.", flush=True)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())

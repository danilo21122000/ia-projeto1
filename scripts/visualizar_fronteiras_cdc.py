"""Desenha fatias dos modelos CDC e contagens de todas as projeções observadas."""

import argparse
from pathlib import Path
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
    conferir_hashes, conferir_modelo, ler_csv, ler_json,
    preparar_avaliacao, salvar_json,
)
from conferir_dados import DOMINIOS_CDC, conferir_valores
from visualizar_fronteiras_cedulas import CORES_FUNDO, METODOS, pontuar_grade, prever_grade


ENTRADAS = ["HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump",
    "AnyHealthcare", "NoDocbcCost", "GenHlth", "MentHlth", "PhysHlth", "DiffWalk",
    "Sex", "Age", "Education", "Income"]
EIXOS = ["BMI", "PhysHlth"]


def conferir_entradas(X):
    if X.empty or X.columns.tolist() != ENTRADAS:
        raise ValueError("São necessárias as 21 entradas CDC na ordem original.")
    regras = conferir_valores(X, DOMINIOS_CDC, {"BMI"})
    if regras[["ausentes", "infinitos", "finitos_fora_regra"]].to_numpy().any():
        raise ValueError("Há entradas que não respeitam as codificações do CDC.")


def montar_fatia(X):
    """Usa valores inteiros nos eixos e medianas válidas nas 19 entradas ocultas."""
    conferir_entradas(X)
    fixos = {nome: float(X[nome].median()) for nome in ENTRADAS if nome not in EIXOS}
    valores = {nome: np.arange(int(X[nome].min()), int(X[nome].max()) + 1) for nome in EIXOS}
    if any(len(v) < 2 for v in valores.values()):
        raise ValueError("As duas entradas dos eixos precisam variar no treino.")
    xx, yy = np.meshgrid(valores[EIXOS[0]], valores[EIXOS[1]])
    grade = pd.DataFrame({nome: np.full(xx.size, valor) for nome, valor in fixos.items()})
    grade[EIXOS[0]], grade[EIXOS[1]] = xx.ravel(), yy.ravel()
    grade = grade[ENTRADAS]
    # Uma mediana fracionária de códigos categóricos seria recusada aqui.
    conferir_entradas(grade)
    parametros = {"entradas": ENTRADAS, "eixos": EIXOS,
        "escolha_eixos": "BMI e PhysHlth; medidas quantitativas ja descritas; sem busca de desempenho",
        "fixos": fixos, "regra_fixos": "medianas individuais do treino completo, verificadas nos dominios",
        "valores_eixos": {nome: v.tolist() for nome, v in valores.items()},
        "n_consultas": len(grade), "dimensoes_grade": [len(valores[EIXOS[1]]), len(valores[EIXOS[0]])],
        "limites_consultas": {nome: [int(v[0]), int(v[-1])] for nome, v in valores.items()},
        "limites_figura": {nome: [float(v[0] - .5), float(v[-1] + .5)] for nome, v in valores.items()},
        "ordem_grade": "meshgrid xy; PhysHlth constante por linha; BMI varia primeiro",
        "escala_consultas": "valores originais; Pipeline aplica escala preservada",
        "fundo": "celulas centradas nos valores inteiros efetivamente consultados",
        "fronteira": "pontuacao zero na logistica/SVM; transicao de rotulos no KNN; interpolacao entre consultas inteiras",
        "contagens_visuais": "todas as linhas agrupadas somente por BMI e PhysHlth; nao altera perfis de 21 entradas",
        "area_circulos_pontos_quadrados": "4 + 8*log10(n_observacoes)",
        "limitacoes": "combinacoes artificiais podem nao ocorrer; fatia nao resume todos os casos; circulos nao codificam classe real"}
    return grade, parametros


def reunir_projecoes(treino, teste, parametros):
    partes = []
    for conjunto, dados in [("treino", treino), ("teste", teste)]:
        parte = dados["X"][EIXOS].copy()
        parte.insert(0, "classe_real", dados["y"].to_numpy())
        parte.insert(0, "conjunto", conjunto)
        parte.insert(0, "perfil", dados["perfis"])
        parte.insert(0, "indice_linha", dados["indices_originais"])
        partes.append(parte)
    pontos = pd.concat(partes, ignore_index=True).sort_values("indice_linha").reset_index(drop=True)
    np.testing.assert_array_equal(pontos["indice_linha"], np.arange(len(pontos)))
    for nome in EIXOS:
        if not pontos[nome].between(*parametros["limites_consultas"][nome]).all():
            raise ValueError("A grade definida pelo treino não abrange todas as projeções observadas.")
    trabalho = pontos.assign(n_treino=pontos["conjunto"].eq("treino").astype(int),
        n_teste=pontos["conjunto"].eq("teste").astype(int),
        n_classe_0=pontos["classe_real"].eq(0).astype(int),
        n_classe_1=pontos["classe_real"].eq(1).astype(int))
    contagens = trabalho.groupby(EIXOS, sort=True).agg(n_observacoes=("indice_linha", "size"),
        n_treino=("n_treino", "sum"), n_teste=("n_teste", "sum"),
        n_classe_0=("n_classe_0", "sum"), n_classe_1=("n_classe_1", "sum")).reset_index()
    np.testing.assert_array_equal(contagens["n_treino"] + contagens["n_teste"], contagens["n_observacoes"])
    np.testing.assert_array_equal(contagens["n_classe_0"] + contagens["n_classe_1"], contagens["n_observacoes"])
    if int(contagens["n_observacoes"].sum()) != len(pontos):
        raise ValueError("As contagens não preservam todas as observações.")
    return pontos, contagens


def preparar_visualizacao():
    avaliacao, treino, teste = preparar_avaliacao("cdc")
    pasta = PROJETO / "results/teste/cdc"
    if ler_json(pasta / "protocolo_avaliacao.json") != avaliacao:
        raise ValueError("O protocolo não corresponde à avaliação preservada.")
    final = ler_json(pasta / "metadados.json")
    if (final["protocolo_sha256"] != assinatura(pasta / "protocolo_avaliacao.json")
            or final["avaliacao_teste_realizada"] is not True or final["novos_ajustes"] is not False):
        raise ValueError("Falta uma avaliação de teste concluída e preservada.")
    conferir_hashes(pasta, final["avaliacoes_sha256"])
    conferir_hashes(pasta, final["artefatos_sha256"])
    grade, parametros = montar_fatia(treino["X"])
    pontos, contagens = reunir_projecoes(treino, teste, parametros)
    registros = {r["metodo"]: r for r in avaliacao["modelos"]}
    if set(registros) != set(METODOS):
        raise ValueError("Faltam os quatro modelos preservados.")
    fontes = ["visualizar_fronteiras_cdc.py", "visualizar_fronteiras_cedulas.py", *FONTES_AVALIACAO]
    contexto = {"formato": 1, "base": "cdc", "parametros_fatia": parametros,
        "n_treino": len(treino["X"]), "n_teste": len(teste["X"]), "n_observacoes": len(pontos),
        "n_posicoes_observadas_no_plano": len(contagens), "modelos": [registros[m] for m in METODOS],
        "dados_sha256": avaliacao["dados_sha256"], "divisoes_sha256": avaliacao["divisoes_sha256"],
        "selecao_metadados_sha256": avaliacao["selecao_metadados_sha256"],
        "avaliacao_protocolo_sha256": assinatura(pasta / "protocolo_avaliacao.json"),
        "avaliacao_metadados_sha256": assinatura(pasta / "metadados.json"),
        "lote_consultas": 512, "threads_numericas": 1, "novos_ajustes": False,
        "novas_metricas_de_teste": False, "rotulos": {"0": "grupo sem diabetes conforme preparacao, incluindo pre-diabetes", "1": "relato de diabetes"},
        "codigo_sha256": {nome: assinatura(PROJETO / "scripts" / nome) for nome in fontes},
        "versoes": {**avaliacao["versoes"], "matplotlib": matplotlib.__version__}}
    return contexto, treino, pontos, contagens, grade


def areas_circulos(contagens):
    return 4 + 8 * np.log10(np.asarray(contagens, dtype=float))


def desenhar(saida, contexto, contagens, grade):
    fatia = contexto["parametros_fatia"]
    valores_x, valores_y = [np.asarray(fatia["valores_eixos"][nome]) for nome in EIXOS]
    xx, yy = np.meshgrid(valores_x, valores_y)
    bordas_x = np.r_[valores_x - .5, valores_x[-1] + .5]
    bordas_y = np.r_[valores_y - .5, valores_y[-1] + .5]
    cmap = ListedColormap(CORES_FUNDO)
    norm = BoundaryNorm([-.5, .5, 1.5], cmap.N)
    fig, eixos = plt.subplots(2, 2, figsize=(12, 10.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.23, top=0.84, wspace=0.12, hspace=0.28)
    fig.suptitle("CDC Diabetes - fatias dos modelos completos", fontsize=15, y=.99)
    fig.text(.5, .955, "BMI e PhysHlth variam; outras 19 entradas fixas nas medianas válidas do treino", ha="center", fontsize=11)
    fig.text(.5, .922, f"{len(grade):,} consultas inteiras por modelo; {contexto['n_observacoes']:,} observações nas contagens".replace(",", "."), ha="center", fontsize=10)
    for eixo, registro in zip(eixos.flat, contexto["modelos"]):
        metodo = registro["metodo"]
        previstas = grade[f"previsao_{metodo}"].to_numpy().reshape(xx.shape)
        eixo.pcolormesh(bordas_x, bordas_y, previstas, cmap=cmap, norm=norm, shading="flat", rasterized=True)
        if metodo == "knn":
            if previstas.min() != previstas.max():
                eixo.contour(xx, yy, previstas, levels=[.5], colors=["#222222"], linewidths=1.2)
        else:
            pontuacoes = grade[f"pontuacao_{metodo}"].to_numpy().reshape(xx.shape)
            if pontuacoes.min() < 0 < pontuacoes.max():
                eixo.contour(xx, yy, pontuacoes, levels=[0], colors=["#222222"], linewidths=1.2)
        eixo.scatter(contagens[EIXOS[0]], contagens[EIXOS[1]], s=areas_circulos(contagens["n_observacoes"]),
            facecolors="none", edgecolors="#333333", linewidths=.45, alpha=.48, rasterized=True)
        if previstas.min() == previstas.max():
            eixo.text(.98, .97, f"Previsão única na grade: classe {previstas.flat[0]}", transform=eixo.transAxes,
                ha="right", va="top", fontsize=9, bbox={"facecolor": "white", "alpha": .85, "edgecolor": "none"})
        eixo.set_title(f"{ROTULOS[metodo]}\n{registro['parametros']}", fontsize=10, pad=8)
        eixo.set_xlim(*fatia["limites_figura"][EIXOS[0]])
        eixo.set_ylim(*fatia["limites_figura"][EIXOS[1]])
        eixo.set_xticks([15, 30, 45, 60, 75, 90])
        eixo.set_yticks([0, 5, 10, 15, 20, 25, 30])
        eixo.spines[["top", "right"]].set_visible(False)
    for eixo in eixos[-1]:
        eixo.set_xlabel("BMI - índice de massa corporal (kg/m²)")
    for eixo in eixos[:, 0]:
        eixo.set_ylabel("PhysHlth - dias nos últimos 30 dias")
    handles = [Patch(facecolor=CORES_FUNDO[0], edgecolor="#286593", label="Fundo: classe prevista 0"),
        Patch(facecolor=CORES_FUNDO[1], edgecolor="#BF5A20", label="Fundo: classe prevista 1"),
        Line2D([], [], color="#222222", label="Fronteira interpolada na grade")]
    for quantidade in [1, 100, 1000]:
        handles.append(Line2D([], [], marker="o", linestyle="none", markerfacecolor="none", color="#333333",
            markersize=float(np.sqrt(areas_circulos(quantidade))), label=f"Círculo: {quantidade} observações"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .093), ncol=3, frameon=False, fontsize=9)
    fig.text(.5, .066, "Cinza: frequência das projeções observadas, sem indicar a classe real; tamanho em escala logarítmica.", ha="center", fontsize=9)
    fig.text(.5, .04, "Os valores das 19 entradas ocultas variam entre observações; a posição no fundo não identifica acerto ou erro.", ha="center", fontsize=9)
    fig.text(.5, .015, "Células: consultas inteiras. Linhas: aproximação entre consultas. Classe 1: relato de diabetes.", ha="center", fontsize=9)
    fig.savefig(saida / "fronteiras.png", dpi=180, facecolor="white")
    fig.savefig(saida / "fronteiras.pdf", dpi=200)
    plt.close(fig)


def executar(saida):
    protegidas = [PROJETO / p for p in ["data", "scripts", "tests", "estudo"]]
    protegidas += [PROJETO / "results" / p for p in ["divisoes", "referencia", "selecao_validacao", "teste", "bootstrap", "piloto_svm", "figuras", "fronteiras/cedulas", *METODOS]]
    if saida in [PROJETO.resolve(), (PROJETO / "results").resolve(), (PROJETO / "results/fronteiras").resolve()] or any(saida.is_relative_to(p.resolve()) for p in protegidas):
        raise ValueError("Escolha uma pasta exclusiva, fora dos dados, fontes e resultados anteriores.")
    print("Conferindo dados, códigos, divisões, seleção e modelos preservados...", flush=True)
    contexto, treino, pontos, contagens, grade = preparar_visualizacao()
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
    print(f"Base: cdc | treino: {contexto['n_treino']} | teste: {contexto['n_teste']}.")
    print("Eixos: BMI (kg/m²) e PhysHlth (dias). Consultas somente nos valores inteiros.")
    print(f"Grade (PhysHlth por BMI): {fatia['dimensoes_grade']} = {len(grade)} consultas por modelo.")
    print("Limites das consultas: mínimos e máximos do treino; meia célula extra apenas na moldura visual.")
    print("Entradas fixas nas medianas do treino, com códigos válidos:")
    for nome, valor in fatia["fixos"].items():
        print(f"  {nome}: {valor:g}")
    print(f"Todas as {len(pontos)} linhas representadas em {len(contagens)} posições observadas no plano.")
    print("Agrupamento somente visual por dois eixos; perfis das divisões continuam usando as 21 entradas.")
    print("Pipeline preservado: 21 entradas por consulta, lotes de 512, uma thread; nenhum novo fit.", flush=True)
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
            print("  Calculando pontuações da mesma grade para a fronteira...", flush=True)
            grade[f"pontuacao_{metodo}"] = pontuar_grade(modelo, grade[ENTRADAS])
        tempos[metodo] = perf_counter() - inicio
        if assinatura(caminho) != registro["modelo_sha256"]:
            raise ValueError("O arquivo de modelo foi alterado durante as consultas.")
        print(f"  Concluído em {tempos[metodo]:.3f} s; classes previstas na grade: {sorted(grade[f'previsao_{metodo}'].unique().tolist())}.", flush=True)
        del modelo
    saida.mkdir(parents=True, exist_ok=True)
    grade.insert(0, "indice_consulta", np.arange(len(grade)))
    grade.to_csv(saida / "grade_e_previsoes.csv", index=False, mode="x")
    pontos.to_csv(saida / "pontos_projetados.csv", index=False, mode="x")
    contagens.to_csv(saida / "contagens_projecoes.csv", index=False, mode="x")
    pd.DataFrame([{"entrada": nome, "valor_fixo": valor} for nome, valor in fatia["fixos"].items()]).to_csv(saida / "valores_fixos.csv", index=False, mode="x")
    desenhar(saida, contexto, contagens, grade)
    arquivos = ["grade_e_previsoes.csv", "pontos_projetados.csv", "contagens_projecoes.csv", "valores_fixos.csv", "fronteiras.png", "fronteiras.pdf"]
    salvar_json(final, {"contexto": contexto, "concluido": True, "novos_ajustes": False,
        "novas_metricas_de_teste": False, "tempos_consultas_segundos": tempos,
        "artefatos_sha256": {nome: assinatura(saida / nome) for nome in arquivos}})
    print(f"\nFiguras, contagens e consultas salvas em: {saida}")
    print(f"Soma das contagens: {int(contagens['n_observacoes'].sum())}; todas as linhas preservadas.")
    print("Fundo = previsão na fatia; círculos cinza = quantidade de observações, sem codificar a classe real.")
    print("Nenhum modelo ou padronizador foi reajustado. Nenhuma métrica de teste nova foi calculada.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saida", type=Path, help="Pasta exclusiva; padrão: results/fronteiras/cdc.")
    args = parser.parse_args()
    try:
        executar((args.saida or PROJETO / "results/fronteiras/cdc").resolve())
    except (OSError, ValueError, KeyError, TypeError, AssertionError) as erro:
        print(f"Não foi possível concluir a figura: {erro}", flush=True)
        return 1
    except KeyboardInterrupt:
        print("\nExecução interrompida. Entradas preservadas; confira possíveis arquivos parciais antes de repetir.", flush=True)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())

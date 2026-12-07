"""Reúne métricas preservadas e comparações em tabelas e um painel final."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from comparar_bootstrap import (
    BASES, COLUNAS_CONTAGENS, METODOS, PROJETO, ROTULOS, agregar_perfis,
    assinatura, carregar_comparacao, conferir_hashes, f1_macro_contagens,
    ler_csv, ler_json, salvar_json,
)
from consolidar_validacao import medidas_da_matriz
from treinar_regressao_logistica import METRICAS


ORDEM = ["referencia", *METODOS]
ARQUIVOS = ["resumo_final.csv", "metricas_por_etapa.csv", "matrizes.csv",
            "comparacoes_bootstrap.csv", "painel_comparacao.png", "painel_comparacao.pdf"]


def conferir_bootstrap(pasta, tabela, contexto):
    meta = ler_json(pasta / "metadados.json")
    if (meta["contexto"] != contexto or meta["concluido"] is not True
            or meta["bootstrap_executado"] is not True
            or meta["novos_ajustes_ou_previsoes"] is not False):
        raise ValueError("O bootstrap não corresponde à comparação preservada.")
    conferir_hashes(pasta, meta["artefatos_sha256"])
    grupos, contagens = agregar_perfis(tabela)
    pd.testing.assert_frame_equal(ler_csv(pasta / "contagens_por_perfil.csv"), grupos)
    resumos = ler_csv(pasta / "resumo.csv")
    if len(resumos) != 1:
        raise ValueError("É necessário um resumo por comparação.")
    resumo = resumos.iloc[0].to_dict()
    protocolo = contexto["protocolo"]
    for campo, esperado in {"base": contexto["base"], **contexto["comparacao"],
                            "n_teste": len(tabela), "perfis_teste": len(grupos),
                            "n_reamostragens": protocolo["n_reamostragens"],
                            "semente": protocolo["semente"]}.items():
        if resumo[campo] != esperado:
            raise ValueError(f"Resumo do bootstrap inconsistente: {campo}.")
    rodadas = ler_csv(pasta / "reamostragens.csv")
    np.testing.assert_array_equal(rodadas["reamostragem"], np.arange(1, protocolo["n_reamostragens"] + 1))
    valores = rodadas[COLUNAS_CONTAGENS].to_numpy()
    if not np.issubdtype(valores.dtype, np.integer) or (valores < 0).any():
        raise ValueError("As contagens reamostradas devem ser inteiras e não negativas.")
    np.testing.assert_array_equal(valores[:, :2].sum(axis=1), valores[:, 4:6].sum(axis=1))
    np.testing.assert_array_equal(valores[:, 2:4].sum(axis=1), valores[:, 6:].sum(axis=1))
    np.testing.assert_array_equal(rodadas["n_linhas"], valores[:, :4].sum(axis=1))
    ambas = (valores[:, :2].sum(axis=1) > 0) & (valores[:, 2:4].sum(axis=1) > 0)
    np.testing.assert_array_equal(rodadas["ambas_classes"], ambas)
    for modelo, fatia in [("A", slice(0, 4)), ("B", slice(4, 8))]:
        np.testing.assert_allclose(rodadas[f"f1_macro_{modelo}"], f1_macro_contagens(valores[:, fatia]), rtol=0, atol=1e-12)
        np.testing.assert_allclose(resumo[f"f1_macro_{modelo}"], f1_macro_contagens(contagens.sum(axis=0)[fatia]), rtol=0, atol=1e-12)
    diferencas = rodadas["f1_macro_A"].to_numpy() - rodadas["f1_macro_B"].to_numpy()
    np.testing.assert_allclose(rodadas["diferenca_A_menos_B"], diferencas, rtol=0, atol=1e-12)
    limites = np.quantile(diferencas, protocolo["quantis"], method=protocolo["interpolacao_quantile"])
    for campo, esperado in {
        "diferenca_observada_A_menos_B": resumo["f1_macro_A"] - resumo["f1_macro_B"],
        "limite_inferior_95": limites[0], "limite_superior_95": limites[1],
        "intervalo_contem_zero": bool(limites[0] <= 0 <= limites[1]),
        "distribuicao_degenerada": bool(np.ptp(diferencas) == 0),
        "previsoes_identicas": tabela["previsao_A"].equals(tabela["previsao_B"]),
        "reamostragens_sem_ambas_classes": int((~ambas).sum()),
        "n_linhas_minimo_reamostrado": int(rodadas["n_linhas"].min()),
        "n_linhas_maximo_reamostrado": int(rodadas["n_linhas"].max()),
    }.items():
        np.testing.assert_allclose(resumo[campo], esperado, rtol=0, atol=1e-12)
    return resumo, {"metadados.json": assinatura(pasta / "metadados.json"), **meta["artefatos_sha256"]}


def preparar_tabelas():
    entradas, contextos, linhas, etapas, matrizes, comparacoes = {}, {}, [], [], [], []

    def ler(caminho):
        entradas[str(caminho.relative_to(PROJETO))] = assinatura(caminho)
        return ler_csv(caminho)

    selecao = ler(PROJETO / "results/selecao_validacao/resumo_validacao.csv")
    referencia = ler(PROJETO / "results/referencia/metricas.csv")
    for base in BASES:
        print(f"Conferindo resultados preservados: {base}...", flush=True)
        tabela, contexto = carregar_comparacao(base)
        contextos[base] = contexto
        entradas.update(contexto["entradas_sha256"])
        pasta_boot = PROJETO / "results/bootstrap" / base
        bootstrap, hashes = conferir_bootstrap(pasta_boot, tabela, contexto)
        comparacoes.append(bootstrap)
        entradas.update({str((pasta_boot / nome).relative_to(PROJETO)): sha for nome, sha in hashes.items()})
        pasta_teste = PROJETO / "results/teste" / base
        teste = ler(pasta_teste / "metricas_teste.csv").set_index("metodo")
        anterior = ler(pasta_teste / "comparacao_treino_validacao_teste.csv").set_index("metodo")
        if len(anterior) != 5 or set(anterior.index) != set(ORDEM):
            raise ValueError("A comparação deve conter os cinco métodos.")
        parte = selecao.loc[selecao["base"].eq(base)].set_index("metodo")
        ref = referencia.loc[referencia["base"].eq(base)].set_index("avaliacao")
        for metodo in ORDEM:
            if metodo == "referencia":
                treino = ref.loc["treino_completo"]
                dobras = ref.loc[[f"validacao_{i}" for i in range(1, 4)], METRICAS]
                cv = dobras.mean().to_dict()
                desvio = float(dobras["f1_macro"].std(ddof=0))
                parametros, ordem = '{"strategy": "most_frequent"}', 0
            else:
                pasta = PROJETO / "results" / metodo
                if metodo != "regressao_logistica":
                    pasta /= base
                medidas = ler(pasta / "metricas_treino.csv")
                medidas = medidas.loc[medidas["base"].eq(base)]
                if len(medidas) != 1:
                    raise ValueError("É necessária uma avaliação de treino por modelo.")
                treino = medidas.iloc[0]
                registro = parte.loc[metodo]
                cv = {campo: float(registro[f"media_validacao_{campo}"]) for campo in METRICAS}
                desvio = float(registro["desvio_padrao_validacao_ddof_0"])
                parametros, ordem = registro["parametros"], int(registro["ordem_validacao"])
            t = teste.loc[metodo]
            for etapa, valores in [("treino", treino), ("teste", t)]:
                medidas_da_matriz(valores)
                n = int(sum(valores[c] for c in ["vn", "fp", "fn", "vp"]))
                esperado = int(t["n_treino"]) if etapa == "treino" else len(tabela)
                if n != esperado or anterior.loc[metodo, "base"] != base:
                    raise ValueError("As matrizes não correspondem aos conjuntos preservados.")
                matrizes.append({"base": base, "metodo": metodo, "etapa": etapa, "observacoes": n,
                    **{campo: int(valores[campo]) for campo in ["vn", "fp", "fn", "vp"]},
                    **{campo: bool(valores[campo]) for campo in ["precisao_0_definida", "precisao_1_definida"]}})
            por_etapa = {"treino": treino, "validacao": cv, "teste": t}
            linha = {"base": base, "metodo": metodo, "parametros": parametros,
                     "ordem_validacao_classificadores": ordem,
                     "selecionado_pela_validacao": ordem == 1,
                     "n_treino": int(t["n_treino"]), "n_teste": len(tabela),
                     "desvio_padrao_validacao_f1_macro_ddof_0": desvio}
            if json.loads(anterior.loc[metodo, "parametros"]) != json.loads(parametros):
                raise ValueError("Os parâmetros diferem da seleção anterior ao teste.")
            for etapa, valores in por_etapa.items():
                etapas.append({"base": base, "metodo": metodo, "etapa": etapa,
                    **{campo: float(valores[campo]) for campo in METRICAS}})
                for campo in ["f1_macro", "acuracia"]:
                    valor = float(valores[campo])
                    np.testing.assert_allclose(valor, anterior.loc[metodo, f"{campo}_{etapa}"], rtol=0, atol=1e-12)
                    linha[f"{campo}_{etapa}"] = valor
            linha.update({f"{campo}_teste": float(t[campo]) for campo in ["precisao_1", "revocacao_1", "f1_1"]})
            linhas.append(linha)
    contexto_final = {"formato": 1, "comparacoes_preservadas": contextos,
        "entradas_sha256": entradas,
        "codigo_sha256": {nome: assinatura(PROJETO / "scripts" / nome) for nome in [Path(__file__).name, "comparar_bootstrap.py"]},
        "ordem_metodos": ORDEM, "classe_positiva": 1, "zero_division": 0,
        "validacao": "media aritmetica das tres dobras; desvio padrao descritivo com ddof=0",
        "treino_knn": "inclui o proprio ponto na busca; avaliacao otimista",
        "inferencia": "duplas registradas antes do teste; intervalos individuais condicionados aos modelos fixos"}
    return (pd.DataFrame(linhas), pd.DataFrame(etapas), pd.DataFrame(matrizes),
            pd.DataFrame(comparacoes), contexto_final)


def desenhar(saida, resumo):
    fig, eixos = plt.subplots(2, 3, figsize=(13.8, 7.8), sharey=True)
    x = np.arange(len(ORDEM))
    nomes = ["Referência", "Logística", "SVM\nlinear", "SVM\nRBF", "KNN"]
    series = [[("Treino", "#777777", "o", "treino"), ("Validação", "#2375ad", "s", "validacao"), ("Teste", "#d36824", "^", "teste")],
              [("Acurácia", "#2375ad", "o", "acuracia"), ("F1 da classe 1", "#d36824", "^", "f1_1")],
              [("Precisão da classe 1", "#2375ad", "o", "precisao_1"), ("Revocação da classe 1", "#d36824", "^", "revocacao_1")]]
    for i, base in enumerate(BASES):
        parte = resumo.loc[resumo["base"].eq(base)].set_index("metodo").loc[ORDEM]
        for j, itens in enumerate(series):
            ax = eixos[i, j]
            for deslocamento, (nome, cor, marcador, campo) in zip(np.linspace(-.14, .14, len(itens)), itens):
                valores = parte[f"f1_macro_{campo}"] if j == 0 else parte[f"{campo}_teste"]
                ax.scatter(x + deslocamento, valores, label=nome, color=cor, marker=marcador, s=38, zorder=3)
            ax.set_xticks(x, nomes, fontsize=9)
            ax.set_ylim(-.03, 1.06)
            ax.set_yticks(np.arange(0, 1.01, .2))
            ax.grid(axis="y", alpha=.25)
            ax.spines[["top", "right"]].set_visible(False)
            if i == 0:
                ax.set_title(["F1 macro nas três etapas", "Acurácia e F1 no teste", "Precisão e revocação no teste"][j], fontsize=11)
                ax.legend(loc="lower right", fontsize=8, framealpha=.95)
        eixos[i, 0].set_ylabel("CDC Diabetes\nValor da métrica" if base == "cdc" else "Cédulas\nValor da métrica")
    fig.suptitle("Comparação dos classificadores nas duas bases", fontsize=14)
    fig.text(.5, .045, "Validação: média de três dobras; treino: avaliação nos próprios dados do ajuste (KNN inclui o próprio ponto).", ha="center", fontsize=9)
    fig.text(.5, .018, "Classe positiva: 1. Precisão da referência indefinida: exibida como 0 por convenção. Pontos deslocados apenas para leitura.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .075, 1, .95))
    fig.savefig(saida / "painel_comparacao.png", dpi=180)
    fig.savefig(saida / "painel_comparacao.pdf")
    plt.close(fig)


def executar(saida):
    protegidas = [PROJETO / p for p in ["data", "scripts", "tests", "estudo", ".venv", ".git"]]
    protegidas += [PROJETO / "results" / p for p in ["divisoes", "conferencia", "estatisticas", "figuras",
        "referencia", "piloto_svm", "selecao_validacao", "teste", "bootstrap", "fronteiras", *METODOS]]
    if (PROJETO.resolve().is_relative_to(saida) or saida == (PROJETO / "results").resolve()
            or any(saida.is_relative_to(p.resolve()) for p in protegidas)):
        raise ValueError("Escolha uma saída exclusiva fora das entradas e dos resultados anteriores.")
    resumo, etapas, matrizes, comparacoes, contexto = preparar_tabelas()
    final = saida / "metadados.json"
    if final.exists():
        meta = ler_json(final)
        if (meta["contexto"] != contexto or meta["concluido"] is not True
                or meta["novos_ajustes_ou_previsoes"] is not False
                or meta["novas_reamostragens"] is not False):
            raise ValueError("A consolidação salva pertence a outro contexto.")
        conferir_hashes(saida, meta["artefatos_sha256"])
        if set(meta["artefatos_sha256"]) != set(ARQUIVOS):
            raise ValueError("O manifesto não contém os seis artefatos esperados.")
        print("Consolidação concluída já salva e conferida; sem regravar arquivos.")
    else:
        if saida.exists() and (not saida.is_dir() or any(saida.iterdir())):
            raise ValueError("A saída deve ser nova ou vazia. Preserve os arquivos existentes.")
        saida.mkdir(parents=True, exist_ok=True)
        for nome, tabela in zip(ARQUIVOS[:4], [resumo, etapas, matrizes, comparacoes]):
            tabela.to_csv(saida / nome, index=False, mode="x")
        desenhar(saida, resumo)
        salvar_json(final, {"contexto": contexto, "concluido": True, "novos_ajustes_ou_previsoes": False,
            "novas_reamostragens": False, "artefatos_sha256": {nome: assinatura(saida / nome) for nome in ARQUIVOS}})
    for base in BASES:
        parte = resumo.loc[resumo["base"].eq(base)]
        print(f"\nBase: {base}")
        exibicao = parte[["metodo", "f1_macro_treino", "f1_macro_validacao", "f1_macro_teste", "f1_1_teste"]].copy()
        exibicao["metodo"] = exibicao["metodo"].map(ROTULOS)
        print(exibicao.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
        print(f"Método selecionado pela validação: {ROTULOS[parte.loc[parte['selecionado_pela_validacao'], 'metodo'].item()]}.")
        melhor = parte.loc[parte["f1_macro_teste"].eq(parte["f1_macro_teste"].max()), "metodo"]
        print(f"Maior F1 macro observado no teste: {', '.join(melhor.map(ROTULOS))}. Não há nova seleção.")
        boot = comparacoes.loc[comparacoes["base"].eq(base)].iloc[0]
        print(f"Bootstrap A − B: {boot['diferenca_observada_A_menos_B']:.8f}; IC percentil de 95%: [{boot['limite_inferior_95']:.8f}, {boot['limite_superior_95']:.8f}].")
    print(f"\nTabelas e painel salvos em: {saida}")
    print("Métricas conferidas com as matrizes; duplas anteriores ao teste preservadas.")
    print("Intervalos contendo zero não demonstram equivalência; o intervalo das cédulas é degenerado.")
    print("Nenhum modelo foi carregado, ajustado ou consultado. Nenhuma nova reamostragem foi sorteada.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saida", type=Path, help="Pasta exclusiva; padrão: results/comparacao_final.")
    args = parser.parse_args()
    try:
        executar((args.saida or PROJETO / "results/comparacao_final").resolve())
    except (OSError, ValueError, KeyError, TypeError, AssertionError) as erro:
        print(f"Não foi possível consolidar os resultados: {erro}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

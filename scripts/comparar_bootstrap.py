"""Compara a dupla preservada por bootstrap pareado dos perfis do teste."""

import argparse
from pathlib import Path
import sys
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from avaliar_teste import (
    BASES, BOOTSTRAP_POSTERIOR, FONTES as FONTES_AVALIACAO, METODOS,
    PROJETO, ROTULOS, assinatura, avaliar_previsoes, conferir_hashes,
    ler_csv, ler_json, preparar_avaliacao, salvar_json,
)


COLUNAS_CONTAGENS = [f"{campo}_{modelo}" for modelo in ["A", "B"] for campo in ["vn", "fp", "fn", "vp"]]


def carregar_comparacao(base):
    protocolo, _, teste = preparar_avaliacao(base)
    pasta = PROJETO / "results/teste" / base
    if ler_json(pasta / "protocolo_avaliacao.json") != protocolo:
        raise ValueError("O protocolo de teste mudou após a avaliação.")
    protocolo_sha = assinatura(pasta / "protocolo_avaliacao.json")
    final = ler_json(pasta / "metadados.json")
    if (final["protocolo_sha256"] != protocolo_sha or final["base"] != base
            or final["avaliacao_teste_realizada"] is not True or final["novos_ajustes"] is not False):
        raise ValueError("Falta uma avaliação de teste concluída com modelos preservados.")
    if protocolo["bootstrap_posterior"] != BOOTSTRAP_POSTERIOR:
        raise ValueError("A comparação não corresponde ao protocolo registrado antes do teste.")
    conferir_hashes(pasta, final["avaliacoes_sha256"])
    conferir_hashes(pasta, final["artefatos_sha256"])
    entradas = {"protocolo_avaliacao.json": protocolo_sha, "metadados.json": assinatura(pasta / "metadados.json"),
                **final["avaliacoes_sha256"], **final["artefatos_sha256"]}
    metodos = ["referencia", *[r["metodo"] for r in protocolo["modelos"]]]
    if set(metodos) != {"referencia", *METODOS} or len(metodos) != 5:
        raise ValueError("Faltam os cinco métodos da avaliação final.")
    metricas = ler_csv(pasta / "metricas_teste.csv").set_index("metodo")
    if len(metricas) != 5 or set(metricas.index) != set(metodos):
        raise ValueError("A tabela de métricas não contém os cinco métodos esperados.")
    previstas = {}
    for metodo in metodos:
        nome_meta = f"metadados_{metodo}.json"
        if nome_meta not in final["avaliacoes_sha256"]:
            raise ValueError("Uma avaliação não está vinculada ao manifesto final.")
        meta = ler_json(pasta / nome_meta)
        if (meta["protocolo_sha256"] != protocolo_sha or meta["metodo"] != metodo or meta["base"] != base
                or meta["avaliacao_teste_realizada"] is not True or meta["modelo_reajustado"] is not False
                or meta["n_teste"] != len(teste["y"])):
            raise ValueError("A avaliação pertence a outro método, conjunto ou protocolo.")
        conferir_hashes(pasta, meta["artefatos_sha256"])
        entradas.update(meta["artefatos_sha256"])
        pred = ler_csv(pasta / f"previsoes_{metodo}.csv")
        for campo, esperado in [("indice_linha", teste["indices_originais"]), ("perfil", teste["perfis"]), ("classe_real", teste["y"])]:
            np.testing.assert_array_equal(pred[campo], esperado)
        medidas = avaliar_previsoes(pred["classe_real"], pred["classe_prevista"])
        for campo, valor in medidas.items():
            np.testing.assert_allclose(meta["medidas"][campo], valor, rtol=0, atol=1e-12)
            np.testing.assert_allclose(metricas.loc[metodo, campo], valor, rtol=0, atol=1e-12)
        previstas[metodo] = pred["classe_prevista"].to_numpy()
    dupla = protocolo["comparacao"]
    a, b = dupla["metodo_a"], dupla["metodo_b"]
    if a == b or a not in METODOS or b not in METODOS:
        raise ValueError("Dupla inválida na comparação registrada.")
    tabela = pd.DataFrame({"indice_linha": teste["indices_originais"], "perfil": teste["perfis"],
        "classe_real": teste["y"].to_numpy(), "previsao_A": previstas[a], "previsao_B": previstas[b]})
    contexto = {"formato": 1, "base": base, "comparacao": dupla,
        "protocolo": protocolo["bootstrap_posterior"], "n_teste": len(tabela),
        "perfis_teste": protocolo["perfis_teste"],
        "ordem_perfis": "primeira ocorrencia na ordem original das linhas do teste",
        "gerador": "numpy.random.default_rng; integers com dtype=int64; um sorteio de G perfis por reamostragem",
        "entradas_sha256": {str((pasta / nome).relative_to(PROJETO)): sha for nome, sha in entradas.items()},
        "codigo_sha256": {nome: assinatura(PROJETO / "scripts" / nome) for nome in ["comparar_bootstrap.py", *FONTES_AVALIACAO]},
        "versoes": {**protocolo["versoes"], "matplotlib": matplotlib.__version__}}
    return tabela, contexto


def agregar_perfis(tabela):
    if tabela.empty or tabela["perfil"].isna().any() or tabela["indice_linha"].duplicated().any():
        raise ValueError("São necessários perfis válidos e índices originais únicos.")
    for campo in ["classe_real", "previsao_A", "previsao_B"]:
        if not tabela[campo].isin([0, 1]).all():
            raise ValueError("Rótulos e previsões devem conter somente 0 e 1.")
    codigos, perfis = pd.factorize(tabela["perfil"], sort=False)
    contagens = np.zeros((len(perfis), 8), dtype=np.int64)
    reais = tabela["classe_real"].to_numpy(dtype=np.int64)
    for deslocamento, coluna in [(0, "previsao_A"), (4, "previsao_B")]:
        celulas = 2 * reais + tabela[coluna].to_numpy(dtype=np.int64) + deslocamento
        np.add.at(contagens, (codigos, celulas), 1)
    grupos = pd.DataFrame(contagens, columns=COLUNAS_CONTAGENS)
    grupos.insert(0, "perfil", perfis)
    grupos.insert(0, "ordem_sorteio", np.arange(len(perfis)))
    return grupos, contagens


def f1_macro_contagens(contagens):
    contagens = np.asarray(contagens)
    if contagens.ndim not in [1, 2] or contagens.shape[-1] != 4 or not np.isfinite(contagens).all() or (contagens < 0).any():
        raise ValueError("Contagens devem ter quatro células não negativas e finitas.")
    vn, fp, fn, vp = np.moveaxis(contagens.astype(float), -1, 0)
    d0, d1 = 2 * vn + fp + fn, 2 * vp + fp + fn
    f0 = np.divide(2 * vn, d0, out=np.zeros_like(d0), where=d0 > 0)
    f1 = np.divide(2 * vp, d1, out=np.zeros_like(d1), where=d1 > 0)
    return (f0 + f1) / 2


def simular(contagens, n_reamostragens, semente, progresso=False):
    if (contagens.ndim != 2 or contagens.shape[1] != 8 or len(contagens) == 0
            or not np.issubdtype(contagens.dtype, np.integer) or (contagens < 0).any()
            or (contagens[:, :4].sum(axis=1) == 0).any() or n_reamostragens < 1):
        raise ValueError("São necessárias contagens inteiras por perfil e reamostragens positivas.")
    np.testing.assert_array_equal(contagens[:, 0] + contagens[:, 1], contagens[:, 4] + contagens[:, 5])
    np.testing.assert_array_equal(contagens[:, 2] + contagens[:, 3], contagens[:, 6] + contagens[:, 7])
    rng = np.random.default_rng(semente)
    totais = np.empty((n_reamostragens, 8), dtype=np.int64)
    for rodada in range(n_reamostragens):
        sorteados = rng.integers(0, len(contagens), size=len(contagens), dtype=np.int64)
        # Somar contagens dos perfis repetidos equivale a repetir todas as suas linhas.
        totais[rodada] = contagens[sorteados].sum(axis=0)
        if progresso and ((rodada + 1) % 500 == 0 or rodada + 1 == n_reamostragens):
            print(f"  Reamostragens: {rodada + 1} de {n_reamostragens}.", flush=True)
    resultados = pd.DataFrame(totais, columns=COLUNAS_CONTAGENS)
    resultados.insert(0, "reamostragem", np.arange(1, n_reamostragens + 1))
    resultados["n_linhas"] = totais[:, :4].sum(axis=1)
    resultados["ambas_classes"] = ((totais[:, 0] + totais[:, 1]) > 0) & ((totais[:, 2] + totais[:, 3]) > 0)
    resultados["f1_macro_A"] = f1_macro_contagens(totais[:, :4])
    resultados["f1_macro_B"] = f1_macro_contagens(totais[:, 4:])
    resultados["diferenca_A_menos_B"] = resultados["f1_macro_A"] - resultados["f1_macro_B"]
    return resultados


def desenhar(saida, contexto, diferencas, observada, limites):
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    if np.ptp(diferencas) == 0:
        ax.axvline(float(diferencas[0]), color="#5b8eae", linewidth=4, label="Todas as reamostragens têm a mesma diferença")
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.set_ylabel("")
    else:
        ax.hist(diferencas, bins=35, color="#5b8eae", edgecolor="white", label="Diferenças nas reamostragens")
        ax.set_ylabel("Quantidade de reamostragens")
    ax.axvspan(*limites, color="#f3c969", alpha=.25, label="Intervalo percentil de 95%")
    ax.axvline(0, color="#333333", linestyle="--", linewidth=1.4, label="Zero")
    ax.axvline(observada, color="#b44231", linewidth=1.6, label="Diferença observada no teste")
    dupla = contexto["comparacao"]
    ax.set(title=f"Bootstrap pareado por perfis — {contexto['base']}",
           xlabel=f"F1 macro(A) − F1 macro(B)\nA: {ROTULOS[dupla['metodo_a']]} | B: {ROTULOS[dupla['metodo_b']]}")
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    ax.legend(fontsize=8)
    fig.savefig(saida / "diferenca_f1.png", dpi=180)
    fig.savefig(saida / "diferenca_f1.pdf")
    plt.close(fig)


def executar(base, saida):
    protegidas = [PROJETO / p for p in ["data", "scripts", "tests"]]
    protegidas += [PROJETO / "results" / p for p in ["teste", "divisoes", "referencia", "selecao_validacao", "piloto_svm", *METODOS]]
    if saida == (PROJETO / "results").resolve() or any(saida.is_relative_to(p.resolve()) for p in protegidas):
        raise ValueError("Escolha uma saída exclusiva fora dos dados, fontes e resultados anteriores.")
    print("Conferindo protocolo, dupla registrada e previsões salvas do teste...", flush=True)
    tabela, contexto = carregar_comparacao(base)
    if contexto["base"] != base:
        raise ValueError("As previsões carregadas pertencem a outra base.")
    final = saida / "metadados.json"
    if final.exists():
        meta = ler_json(final)
        if (meta["contexto"] != contexto or meta["concluido"] is not True
                or meta["bootstrap_executado"] is not True or meta["novos_ajustes_ou_previsoes"] is not False):
            raise ValueError("A pasta pertence a outro código, protocolo ou conjunto de previsões.")
        conferir_hashes(saida, meta["artefatos_sha256"])
        print("Comparação concluída já salva e conferida; sem repetir reamostragens.")
    else:
        if saida.exists() and (not saida.is_dir() or any(saida.iterdir())):
            raise ValueError("A saída deve ser nova ou vazia. Preserve arquivos parciais para conferência.")
        grupos, contagens = agregar_perfis(tabela)
        if len(tabela) != contexto["n_teste"] or len(grupos) != contexto["perfis_teste"]:
            raise ValueError("A quantidade de linhas ou perfis difere do teste preservado.")
        total = contagens.sum(axis=0)
        a, b = float(f1_macro_contagens(total[:4])), float(f1_macro_contagens(total[4:]))
        for coluna, esperado in [("previsao_A", a), ("previsao_B", b)]:
            np.testing.assert_allclose(avaliar_previsoes(tabela["classe_real"], tabela[coluna])["f1_macro"], esperado, rtol=0, atol=1e-12)
        protocolo = contexto["protocolo"]
        dupla = contexto["comparacao"]
        print(f"\nBase: {base} | teste: {len(tabela)} linhas | {len(grupos)} perfis.")
        print(f"A: {ROTULOS[dupla['metodo_a']]} | B: {ROTULOS[dupla['metodo_b']]}")
        print("Perfis inteiros, com reposição; mesmos sorteios para A e B; previsões fixas.", flush=True)
        inicio = perf_counter()
        resultados = simular(contagens, protocolo["n_reamostragens"], protocolo["semente"], progresso=True)
        diferencas = resultados["diferenca_A_menos_B"].to_numpy()
        limites = np.quantile(diferencas, protocolo["quantis"], method=protocolo["interpolacao_quantile"])
        duracao = perf_counter() - inicio
        resumo = {"base": base, **dupla, "n_teste": len(tabela), "perfis_teste": len(grupos),
            "f1_macro_A": a, "f1_macro_B": b, "diferenca_observada_A_menos_B": a - b,
            "limite_inferior_95": float(limites[0]), "limite_superior_95": float(limites[1]),
            "intervalo_contem_zero": bool(limites[0] <= 0 <= limites[1]),
            "distribuicao_degenerada": bool(np.ptp(diferencas) == 0),
            "previsoes_identicas": bool(tabela["previsao_A"].equals(tabela["previsao_B"])),
            "reamostragens_sem_ambas_classes": int((~resultados["ambas_classes"]).sum()),
            "n_linhas_minimo_reamostrado": int(resultados["n_linhas"].min()),
            "n_linhas_maximo_reamostrado": int(resultados["n_linhas"].max()),
            "n_reamostragens": protocolo["n_reamostragens"], "semente": protocolo["semente"],
            "tempo_bootstrap_segundos": duracao}
        saida.mkdir(parents=True, exist_ok=True)
        grupos.to_csv(saida / "contagens_por_perfil.csv", index=False, mode="x")
        resultados.to_csv(saida / "reamostragens.csv", index=False, mode="x")
        pd.DataFrame([resumo]).to_csv(saida / "resumo.csv", index=False, mode="x")
        desenhar(saida, contexto, diferencas, a - b, limites)
        arquivos = ["contagens_por_perfil.csv", "reamostragens.csv", "resumo.csv", "diferenca_f1.png", "diferenca_f1.pdf"]
        salvar_json(final, {"contexto": contexto, "concluido": True, "novos_ajustes_ou_previsoes": False,
            "bootstrap_executado": True, "artefatos_sha256": {nome: assinatura(saida / nome) for nome in arquivos}})
    resumo = ler_csv(saida / "resumo.csv").iloc[0]
    print(f"\nF1 macro(A): {resumo['f1_macro_A']:.8f}; F1 macro(B): {resumo['f1_macro_B']:.8f}.")
    print(f"Diferença observada A − B: {resumo['diferenca_observada_A_menos_B']:.8f}.")
    print(f"Intervalo percentil de 95%: [{resumo['limite_inferior_95']:.8f}, {resumo['limite_superior_95']:.8f}].")
    print(f"Intervalo contém zero: {bool(resumo['intervalo_contem_zero'])}.")
    if resumo["distribuicao_degenerada"]:
        print("Todas as diferenças reamostradas são iguais: intervalo degenerado, sem demonstrar equivalência em dados novos.")
    elif resumo["intervalo_contem_zero"]:
        print("Esta análise não sustenta uma diferença com sinal definido; não demonstra equivalência.")
    else:
        print("O intervalo exclui zero sob este procedimento e suas hipóteses; a conclusão permanece condicionada aos modelos e dados.")
    print(f"Reamostragens sem ambas as classes: {int(resumo['reamostragens_sem_ambas_classes'])}; nenhuma foi descartada.")
    print("Inferência aproximada, por perfis, com modelos fixos. Intervalos individuais por base.")
    print(f"Resultados salvos em: {saida}")
    print("Nenhum modelo foi carregado, ajustado ou consultado; previsões e resultados de teste preservados.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, choices=BASES)
    parser.add_argument("--saida", type=Path, help="Pasta exclusiva; padrão: results/bootstrap/<base>.")
    args = parser.parse_args()
    try:
        executar(args.base, (args.saida or PROJETO / "results/bootstrap" / args.base).resolve())
    except (OSError, ValueError, KeyError, TypeError, AssertionError) as erro:
        print(f"Não foi possível concluir o bootstrap: {erro}", flush=True)
        return 1
    except KeyboardInterrupt:
        print("\nReamostragem interrompida. Entradas preservadas; arquivos parciais de saída devem ser conferidos antes de repetir.", flush=True)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())

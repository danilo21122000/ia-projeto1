"""Verifica o interpretador e a importação das dependências do projeto."""

import importlib
from importlib.metadata import version
from pathlib import Path
import sys


DEPENDENCIAS = (
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("scikit-learn", "sklearn"),
    ("scipy", "scipy"),
)


def main():
    print(f"Python: {sys.version.split()[0]}")
    print(f"Interpretador: {Path(sys.executable).absolute()}")

    ambiente_virtual = sys.prefix != sys.base_prefix
    print(f"Ambiente virtual ativo: {'SIM' if ambiente_virtual else 'NAO'}")
    print("\nDependências:")

    falhas = []
    for pacote, modulo in DEPENDENCIAS:
        try:
            importlib.import_module(modulo)
            print(f"  OK  {pacote} == {version(pacote)}")
        except (ImportError, OSError) as erro:
            falhas.append(pacote)
            print(f"  ERRO  {pacote}: {erro}")

    if not ambiente_virtual:
        print("\nAtive o ambiente do projeto com: source .venv/bin/activate")
    if falhas:
        print("\nConfira a instalação com: python -m pip install -r requirements.txt")
    if falhas or not ambiente_virtual:
        print("\nVerificação incompleta. Resolva as mensagens acima antes de continuar.")
        return 1

    print("\nVerificação concluída: as cinco bibliotecas puderam ser importadas.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

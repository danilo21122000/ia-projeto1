# Arquivos originais

Obtenha os dados nas fontes e coloque os arquivos abaixo em `data/raw/`.
Os arquivos originais não são distribuídos neste repositório.

| Arquivo | Fonte | Dimensões, incluindo o alvo |
|---|---|---|
| `cdc_diabetes.arff` | [OpenML 46841, versão 2](https://www.openml.org/d/46841) | 253.680 × 22 |
| `BankNote_Authentication.csv` | [Bank Note Authentication, Kaggle](https://www.kaggle.com/datasets/ritesaluja/bank-note-authentication-uci-data) | 1.372 × 5 |

Assinaturas dos arquivos usados nos experimentos:

```text
MD5 CDC:
cf5cca758dd780794493e4844d9d93e0

SHA-256 CDC:
5161772f9b06c0aaa3b35d135aff4713724bd2b142ae7e0e6d6452e9545085f9

SHA-256 cédulas:
0787e50299c198e919276660edf98dd5dcb94951ad81435b3ab61afb666936c9
```

No Linux, confira os dois SHA-256 com:

```bash
sha256sum data/raw/cdc_diabetes.arff data/raw/BankNote_Authentication.csv
```

Mantenha os nomes, o conteúdo e a ordem original das linhas. O README
principal contém os comandos de download e inspeção. A documentação da base
das cédulas também está na [UCI](https://archive.ics.uci.edu/dataset/267/banknote+authentication).

# Classificação com métodos tradicionais

Mini-projeto I da disciplina de Inteligência Artificial. Comparação de
regressão logística, SVM linear, SVM gaussiana (RBF) e KNN nas bases completas
CDC Diabetes e Bank Note Authentication.

## Conteúdo

```text
scripts/                 leitura, preparação, modelos, avaliação e figuras
tests/                   testes com dados fictícios
data/README.md           obtenção e identificação dos dados originais
resultados_publicados/   tabelas e divisões dos experimentos do relatório
requirements.txt         versões das dependências Python
.python-version          versão de referência do Python
```

Os dados originais são obtidos nas fontes indicadas abaixo. Os modelos
treinados em `.joblib` e os arquivos completos de execução podem ser
fornecidos mediante solicitação. Também podem ser gerados pelos comandos
de reprodução deste README.

As novas execuções gravam suas saídas em `results/`, que fica fora do Git.
As tabelas em `resultados_publicados/` preservam os resultados apresentados
no relatório e não são sobrescritas por esses comandos. São tabelas para
consulta, não uma execução incompleta para retomar.

## Bases de dados

| Base | Registros | Entradas | Classe 0 | Classe 1 |
|---|---:|---:|---:|---:|
| CDC Diabetes | 253.680 | 21 | 218.334 | 35.346 |
| Bank Note Authentication | 1.372 | 4 | 762 | 610 |

- **CDC:** [OpenML 46841, versão 2](https://www.openml.org/d/46841), alvo
  `Diabetes_binary`. Conforme o
  [código de preparação de Alex Teboul, versão 5](https://www.kaggle.com/code/alexteboul/diabetes-health-indicators-dataset-notebook),
  a classe 1 corresponde ao relato de diabetes. A classe 0 reúne ausência
  de diabetes, pré-diabetes e diabetes apenas durante a gestação.
- **Cédulas:** [CSV do Kaggle](https://www.kaggle.com/datasets/ritesaluja/bank-note-authentication-uci-data),
  com documentação na [UCI](https://archive.ics.uci.edu/dataset/267/banknote+authentication).
  As entradas são `variance`, `skewness`, `curtosis` e `entropy`; o alvo é
  `class`. Adota-se 0 para genuínas e 1 para falsas, conforme a seção 3.1 de
  [A Novel Convergence Analysis for the Stochastic Proximal Point Algorithm](https://openreview.net/pdf/cb17f6a1dbd765a43b582a89153bb679d56de369.pdf).
  O resumo da UCI não explicita essa correspondência entre códigos e classes.

A classe positiva é 1 nas duas bases. Todas as linhas foram mantidas,
inclusive entradas repetidas e perfis com rótulos diferentes.

## Ambiente

Ambiente de referência: **Python 3.12.3 no Linux**. As dependências estão
fixadas em `requirements.txt`. As conferências de resultados salvos comparam
as versões do Python e das bibliotecas; ao reutilizar um pacote de modelos,
mantenha as versões registradas nele.

Na raiz do repositório, confira a versão e prepare o ambiente:

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python scripts/verificar_ambiente.py
```

O primeiro comando deve indicar `Python 3.12.3` para reproduzir o ambiente
de referência. Em Debian/Ubuntu, a criação do ambiente virtual depende do
pacote de sistema `python3-venv`.

## Obtenção e conferência dos dados

Execute os comandos abaixo na raiz do repositório, com o ambiente ativado.
Pare e confira a mensagem se algum comando terminar com erro.

### CDC

```bash
mkdir -p data/raw
curl --fail --location --output data/raw/cdc_diabetes.arff https://www.openml.org/datasets/0004/46841/dataset_46841.arff
md5sum data/raw/cdc_diabetes.arff
```

O MD5 esperado é `cf5cca758dd780794493e4844d9d93e0`.

### Cédulas

Baixe o conjunto na página do Kaggle indicada acima. Extraia
`BankNote_Authentication.csv` para `data/raw/`, preservando o nome e a ordem
original das linhas. Os dois arquivos esperados são:

```text
data/raw/cdc_diabetes.arff
data/raw/BankNote_Authentication.csv
```

Confira os arquivos e gere as estatísticas:

```bash
python scripts/inspecionar_cdc.py
python scripts/inspecionar_cedulas.py
python scripts/conferir_dados.py
python scripts/descrever_cdc.py
python scripts/descrever_cedulas.py
```

Os SHA-256 dos arquivos originais estão em `data/README.md` e no registro das
divisões em `resultados_publicados/divisoes/metadados.json`. Mudanças nos
bytes do arquivo, como conversão das quebras de linha, alteram sua assinatura.

## Protocolo experimental

Cada perfil é a combinação exata das entradas, sem o alvo. Todas as
ocorrências de um perfil permanecem juntas nas divisões. Perfis não são
identificadores individuais de pessoas ou cédulas.

- Teste: primeira partição de `StratifiedGroupKFold` com cinco partes,
  embaralhamento e semente 42, reservando aproximadamente 20% da base.
- Validação: três dobras no treino, pelo mesmo método e com semente 42.
- Preparação: `StandardScaler` dentro do `Pipeline`, ajustado apenas na
  parcela de treino de cada rodada.
- Seleção: maior média do F1 macro nas três validações, antes do teste.
- Pesos: `balanced` para logística e SVMs no CDC; pesos uniformes nas
  cédulas. KNN com votação uniforme nas duas bases.
- Métricas: acurácia, precisão, revocação, F1 por classe, F1 macro e matriz
  de confusão. Denominadores nulos usam `zero_division=0`, com indicadores
  de definição nos arquivos de métricas.

| Método | Configurações avaliadas |
|---|---|
| Regressão logística | `C = 0.1, 1, 10` |
| SVM linear | `C = 0.1, 1` |
| SVM RBF | `C = 0.1, 1`; `gamma = scale, 0.1` |
| KNN | `k = 5, 15, 31`; distância euclidiana; busca exata |

## Reprodução dos experimentos

Comece com `results/` ausente ou vazio. Não copie apenas parte dos arquivos
de uma execução anterior para essa pasta: os scripts verificam assinaturas,
modelos, versões e vínculos entre etapas. Uma execução interrompida deve ser
conferida antes de continuar; algumas etapas concluídas podem ser reutilizadas,
mas nem todas aceitam repetir o mesmo comando.

### 1. Divisões e referência

```bash
python scripts/preparar_divisoes.py
python scripts/avaliar_referencia.py
```

As divisões esperadas têm os seguintes tamanhos:

| Base | Treino | Teste | Validação 1 | Validação 2 | Validação 3 |
|---|---:|---:|---:|---:|---:|
| CDC | 202.943 | 50.737 | 67.649 | 67.647 | 67.647 |
| Cédulas | 1.097 | 275 | 366 | 365 | 366 |

As três validações compõem o treino. Os índices originais também estão
preservados em `resultados_publicados/divisoes/` para comparação.

### 2. Treinamento e seleção dos quatro métodos

```bash
python -u scripts/treinar_regressao_logistica.py
python -u scripts/treinar_svm.py --base cedulas --kernel linear --processos 4
python -u scripts/treinar_svm.py --base cedulas --kernel rbf --processos 4
python -u scripts/treinar_svm.py --base cdc --kernel linear --processos 4
python -u scripts/treinar_svm.py --base cdc --kernel rbf --processos 4
python -u scripts/treinar_knn.py --base cedulas --processos 4
python -u scripts/treinar_knn.py --base cdc --processos 4
```

Cada comando faz a busca nas três dobras e um novo ajuste da configuração
escolhida em todo o treino. Os modelos `.joblib`, as métricas e os registros
da execução são salvos em `results/`. No KNN, a avaliação do próprio treino
inclui a observação consultada entre os candidatos a vizinhos.

As SVMs no CDC são a parte mais demorada. Na execução original, busca,
reajuste e avaliação do treino levaram aproximadamente 75 minutos para a
linear e 133 minutos para a RBF. Esses tempos variam com o computador.
`--processos` aceita de 1 a 4; cada ajuste da SVM pode usar até 512 MiB de
cache, além dos dados e das demais estruturas. O padrão usa até quatro
processos e uma thread numérica por processo.

O script `medir_custo_svm.py` permite medir uma única configuração em uma
dobra antes da busca completa. Esse piloto é opcional para a reprodução e
não substitui as buscas acima.

### 3. Registro da seleção, teste e bootstrap

```bash
python scripts/consolidar_validacao.py
python -u scripts/avaliar_teste.py --base cedulas
python -u scripts/avaliar_teste.py --base cdc
python -u scripts/comparar_bootstrap.py --base cedulas
python -u scripts/comparar_bootstrap.py --base cdc
python -u scripts/consolidar_resultados_finais.py
```

A consolidação da validação registra os dois melhores métodos por base antes
das previsões de teste: logística e RBF no CDC; RBF e KNN nas cédulas. O teste
avalia a referência e os quatro classificadores, sem novos ajustes.

O bootstrap usa previsões fixas, 5.000 reamostragens pareadas por perfis,
semente 42 e intervalo percentil de 95%. Os mesmos perfis são sorteados para
os dois métodos de cada dupla. Os intervalos não medem a variação de novos
treinamentos nem demonstram equivalência quando incluem zero.

### 4. Visualizações

```bash
python scripts/visualizar_cdc.py
python scripts/visualizar_cedulas.py
python -u scripts/visualizar_fronteiras_cedulas.py
python -u scripts/visualizar_fronteiras_cdc_genhlth.py
```

Nas cédulas, a fatia varia `variance` e `skewness`, mantendo `curtosis` e
`entropy` nas medianas do treino. No CDC, varia `BMI` e as cinco categorias
de `GenHlth`, mantendo as outras 19 entradas nas medianas do treino. Os
modelos completos são consultados com suas quatro ou 21 entradas, sem
reajuste. Os pontos projetados podem ter outros valores nas entradas fixadas;
sua posição sobre a cor do fundo não identifica, sozinha, um erro real.

As figuras dos experimentos são gravadas em `results/`. A diagramação das
imagens usadas no relatório pode diferir das figuras produzidas por esses
comandos.

## Resultados apresentados

| Método | F1 macro no teste CDC | F1 macro no teste cédulas |
|---|---:|---:|
| Referência | 0,462555 | 0,357477 |
| Regressão logística | 0,632132 | 0,996314 |
| SVM linear | 0,621985 | 0,981654 |
| SVM RBF | 0,632267 | 1,000000 |
| KNN | 0,591185 | 1,000000 |

A seleção pela validação foi logística no CDC e RBF nas cédulas. O maior
valor observado no teste não foi usado para refazer essa escolha. No CDC,
o intervalo de 95% para a diferença de F1 macro entre logística e RBF foi
[-0,00298380; 0,00277697]. Nas cédulas, RBF e KNN acertaram os mesmos 275
casos, com intervalo degenerado [0; 0], sem demonstrar equivalência em dados novos.

As tabelas completas, configurações avaliadas, divisões e resultados do
bootstrap estão em `resultados_publicados/`. O manifesto dessa pasta registra
as assinaturas dos arquivos para conferência.

## Testes

```bash
python -m unittest discover -s tests -v
```

Os testes usam dados fictícios e verificam divisões por perfis, métricas,
buscas, avaliação, bootstrap e consistência dos resultados. Não exigem baixar
as bases nem repetem os treinamentos completos do CDC.

## Relatório

O relatório fica separado do repositório. Aqui estão o código, as instruções
de reprodução e as tabelas dos experimentos.

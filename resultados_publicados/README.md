# Resultados dos experimentos

Esta pasta preserva tabelas e divisões dos experimentos descritos no relatório.
As saídas de novas execuções são gravadas em `results/`, separadamente.

- `comparacao_final/`: métricas de treino, validação e teste, matrizes de
  confusão, parâmetros selecionados e intervalos de bootstrap.
- `estatisticas/`: resumos descritivos das duas bases.
- `conferencia/`: verificações de valores, perfis e repetições.
- `divisoes/`: índices originais de treino, teste e três dobras, resumo e
  metadados das divisões. Os índices começam em zero e os perfis não são
  identificadores de pessoas ou cédulas.
- `regressao_logistica/`, `svm_linear/`, `svm_rbf/` e `knn/`: buscas de
  hiperparâmetros e métricas de cada dobra nas duas bases.
- `bootstrap/`: resumos, contagens por perfil e 5.000 reamostragens por base.
- `manifesto.json`: versões, dados e assinaturas SHA-256 dos arquivos preservados.

`validacao` designa a média aritmética das três dobras, com o mesmo peso para
cada rodada. Os desvios entre dobras usam `ddof=0` e são descritivos. As
métricas de treino usam os próprios exemplos do ajuste; no KNN, o próprio
ponto está disponível na busca. A precisão indefinida é registrada como zero,
com os indicadores correspondentes nas tabelas de contagens.

A ordenação dos classificadores usa somente a validação. O melhor valor
observado no teste não muda essa seleção. Os intervalos do bootstrap são
individuais por base e condicionados aos modelos fixos; incluir zero não
demonstra equivalência. O intervalo [0; 0] das cédulas é degenerado porque
os dois métodos fizeram previsões idênticas e corretas no teste.

Estas tabelas não contêm todos os arquivos necessários para retomar um
treinamento ou recarregar um modelo. Para refazer os experimentos, siga a
sequência do README principal com uma pasta `results/` nova. Os modelos e os
registros completos de execução podem ser fornecidos mediante solicitação.

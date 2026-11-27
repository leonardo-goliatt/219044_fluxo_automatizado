# Relatório comparativo de desempenho preditivo

**Data de geração:** 2026-11-27 14:29 UTC  
**Entrada:** `model_results.json`  
**Dados:** 195 observações, 5 preditores; alvo `UCS (Mpa)`  
**Validação:** 5 folds × 5 sementes distintas (25 divisões pareadas)

## Síntese

Entre as configurações avaliadas, **Random forest regressor (RF)** obteve a maior média do índice composto (59.50/100). Esse ranking é relativo aos quatro modelos e aos folds deste experimento. As diferenças devem ser interpretadas em conjunto com as métricas individuais e os testes pareados.

## Dados e desenho experimental

O experimento usa `data/data.csv` com 195 linhas e 5 variáveis preditoras. A coluna-alvo é `UCS (Mpa)`. Hash SHA-256 do CSV: `e6c8a43960a7a300…`.

Foi aplicada validação cruzada repetida: cinco folds embaralhados para cada uma das sementes 42, 123, 2024, 2025, 31415. Cada par modelo–fold é comparado no mesmo conjunto de teste. O escalonamento dos preditores está dentro do pipeline de cada modelo e é ajustado apenas com o fold de treino, evitando vazamento de informação do conjunto de teste.

### Configurações avaliadas

| Código/modelo | Estimador | Parâmetros | Pré-processamento |
| --- | --- | --- | --- |
| LR — Regressão linear | sklearn.linear_model.LinearRegression | {"fit_intercept": true} | StandardScaler ajustado somente nos dados de treino de cada fold. |
| KNN — KNN regressor | sklearn.neighbors.KNeighborsRegressor | {"n_neighbors": 5, "p": 2, "weights": "uniform"} | StandardScaler ajustado somente nos dados de treino de cada fold. |
| SVR — SVR (substitui SVC para regressão) | sklearn.svm.SVR | {"C": 1.0, "epsilon": 0.1, "gamma": "scale", "kernel": "rbf"} | StandardScaler ajustado somente nos dados de treino de cada fold. |
| RF — Random forest regressor | sklearn.ensemble.RandomForestRegressor | {"criterion": "squared_error", "max_features": 1.0, "n_estimators": 300, "n_jobs": -1, "random_state": "seed + índice do fold"} | Nenhum escalonamento; modelo baseado em árvores. |

**Nota de modelagem:** o pedido mencionava SVC, mas SVC é um classificador e o alvo UCS é contínuo. Foi usado SVR (Support Vector Regression), a variante de regressão de máquinas de vetores de suporte.

## Métricas e índice composto

R² é melhor quanto maior; RMSE e MAPE são melhores quanto menores. O RMSE está na unidade da UCS. O MAPE é apresentado em porcentagem.

Para reunir as três métricas, cada resultado de fold foi min–max normalizado entre todos os modelos e folds. R² foi orientado para que maior seja melhor; RMSE e MAPE foram invertidos. O índice é a média simples das três pontuações normalizadas, multiplicada por 100; cada métrica tem peso de 1/3. Os limites usados foram: R² [0.5766, 0.8369]; RMSE [1.4831, 2.1751]; MAPE (%) [4.0618, 6.3418].

O índice composto é comparativo e dependente do conjunto de modelos avaliado: incluir ou retirar um modelo pode alterar os limites e, portanto, as pontuações. Ele não substitui a interpretação das métricas originais.

## Resultados

Os valores na tabela são média ± desvio-padrão entre os folds de teste. Para R², RMSE e MAPE há 25 observações por modelo.

| Modelo | R² (média ± DP) | RMSE (média ± DP) | MAPE % (média ± DP) | Índice composto (média ± DP) | Posição |
| --- | --- | --- | --- | --- | --- |
| RF — Random forest regressor | 0.7468 ± 0.0444 | 1.7720 ± 0.1433 | 5.0903 ± 0.3860 | 59.50 ± 16.45 | 1 |
| LR — Regressão linear | 0.7393 ± 0.0521 | 1.7925 ± 0.1396 | 5.1641 ± 0.4736 | 56.48 ± 18.78 | 2 |
| KNN — KNN regressor | 0.7187 ± 0.0568 | 1.8632 ± 0.1483 | 5.3573 ± 0.5066 | 47.61 ± 20.03 | 3 |
| SVR — SVR (substitui SVC para regressão) | 0.7127 ± 0.0444 | 1.8893 ± 0.1390 | 5.3399 ± 0.4168 | 45.84 ± 16.25 | 4 |

![Comparação de R², RMSE e MAPE entre modelos](figures/metrics_comparison.png)

**Figura 1.** Desempenho nos folds de teste. As barras de erro representam ±1 desvio-padrão entre os 25 folds; para RMSE e MAPE, valores menores indicam melhor desempenho.

![Índice composto de desempenho por modelo](figures/composite_performance.png)

**Figura 2.** Índice composto por modelo. As barras de erro representam ±1 desvio-padrão entre folds.

## Comparações estatísticas

Foram realizados testes t pareados corrigidos para validação cruzada repetida, comparando os 25 resultados de cada par nos mesmos folds. O erro-padrão usa a correção de reamostragem `SE = √[(1/n + média(n_teste/n_treino)) × s²_d]`, com n igual ao número de folds e s²_d a variância das diferenças pareadas. Essa correção reduz a subestimação do erro-padrão causada pela sobreposição dos conjuntos de treino.

Os testes são bicaudais. O IC de 95% é nominal e incorpora a correção de reamostragem, mas não é simultâneo. Os p-valores foram ajustados pelo procedimento de Holm sobre as 24 comparações (seis pares × quatro desfechos, incluindo o índice composto). Considerou-se α=0,05. A diferença Δ é calculada como modelo A − modelo B; portanto, para RMSE e MAPE um Δ negativo favorece A, enquanto para R² e índice composto um Δ positivo favorece A.

Após o ajuste de Holm para as 24 comparações pareadas, nenhuma diferença atingiu o nível de 5%. Isso significa que os dados não fornecem evidência suficiente para declarar superioridade estatística entre os pares avaliados; não demonstra equivalência.

### R²

| Comparação | Δ A−B | IC 95% nominal | t | p bruto | p Holm | Melhor estimativa | Conclusão |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LR vs KNN | 0.0206 | [-0.0299; 0.0712] | 0.843 | 0.4078 | 1.0000 | LR | Não significativa |
| LR vs SVR | 0.0266 | [-0.0115; 0.0647] | 1.442 | 0.1621 | 1.0000 | LR | Não significativa |
| LR vs RF | -0.0075 | [-0.0493; 0.0343] | -0.369 | 0.7152 | 1.0000 | RF | Não significativa |
| KNN vs SVR | 0.0060 | [-0.0416; 0.0536] | 0.259 | 0.7979 | 1.0000 | KNN | Não significativa |
| KNN vs RF | -0.0281 | [-0.0674; 0.0111] | -1.479 | 0.1522 | 1.0000 | RF | Não significativa |
| SVR vs RF | -0.0341 | [-0.0732; 0.0050] | -1.799 | 0.0846 | 1.0000 | RF | Não significativa |

### RMSE

| Comparação | Δ A−B | IC 95% nominal | t | p bruto | p Holm | Melhor estimativa | Conclusão |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LR vs KNN | -0.0707 | [-0.2347; 0.0933] | -0.890 | 0.3825 | 1.0000 | LR | Não significativa |
| LR vs SVR | -0.0968 | [-0.2320; 0.0384] | -1.478 | 0.1525 | 1.0000 | LR | Não significativa |
| LR vs RF | 0.0205 | [-0.1236; 0.1646] | 0.293 | 0.7717 | 1.0000 | RF | Não significativa |
| KNN vs SVR | -0.0261 | [-0.1892; 0.1370] | -0.330 | 0.7441 | 1.0000 | KNN | Não significativa |
| KNN vs RF | 0.0912 | [-0.0367; 0.2191] | 1.472 | 0.1541 | 1.0000 | RF | Não significativa |
| SVR vs RF | 0.1173 | [-0.0174; 0.2520] | 1.798 | 0.0848 | 1.0000 | RF | Não significativa |

### MAPE (%)

| Comparação | Δ A−B | IC 95% nominal | t | p bruto | p Holm | Melhor estimativa | Conclusão |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LR vs KNN | -0.1932 | [-0.7768; 0.3903] | -0.683 | 0.5009 | 1.0000 | LR | Não significativa |
| LR vs SVR | -0.1758 | [-0.6416; 0.2899] | -0.779 | 0.4435 | 1.0000 | LR | Não significativa |
| LR vs RF | 0.0738 | [-0.4510; 0.5986] | 0.290 | 0.7742 | 1.0000 | RF | Não significativa |
| KNN vs SVR | 0.0174 | [-0.4463; 0.4811] | 0.078 | 0.9389 | 1.0000 | SVR | Não significativa |
| KNN vs RF | 0.2670 | [-0.2369; 0.7710] | 1.094 | 0.2850 | 1.0000 | RF | Não significativa |
| SVR vs RF | 0.2496 | [-0.1700; 0.6692] | 1.228 | 0.2314 | 1.0000 | RF | Não significativa |

### Índice composto (0–100)

| Comparação | Δ A−B | IC 95% nominal | t | p bruto | p Holm | Melhor estimativa | Conclusão |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LR vs KNN | 8.8720 | [-13.5713; 31.3154] | 0.816 | 0.4226 | 1.0000 | LR | Não significativa |
| LR vs SVR | 10.6395 | [-6.6183; 27.8973] | 1.272 | 0.2154 | 1.0000 | LR | Não significativa |
| LR vs RF | -3.0234 | [-22.3052; 16.2584] | -0.324 | 0.7490 | 1.0000 | RF | Não significativa |
| KNN vs SVR | 1.7675 | [-18.1149; 21.6499] | 0.183 | 0.8560 | 1.0000 | KNN | Não significativa |
| KNN vs RF | -11.8954 | [-29.9180; 6.1272] | -1.362 | 0.1858 | 1.0000 | RF | Não significativa |
| SVR vs RF | -13.6629 | [-30.3484; 3.0225] | -1.690 | 0.1040 | 1.0000 | RF | Não significativa |

## Interpretação e limitações

O índice composto e as métricas resumem desempenho preditivo sob as divisões avaliadas, não garantem desempenho em uma população ou domínio externo. O conjunto contém 195 observações; as configurações foram avaliadas sem busca de hiperparâmetros, portanto as diferenças refletem as configurações documentadas e não necessariamente o potencial máximo de cada algoritmo.

Embora o teste corrigido trate parcialmente a dependência entre folds, a validação cruzada repetida não cria amostras independentes. Os p-valores devem ser interpretados com cautela, especialmente para o índice composto, que é derivado das mesmas três métricas. Recomenda-se validar a conclusão em novos dados e definir previamente pesos do índice se ele for usado como critério decisório.

### Reprodutibilidade

- Sementes: `[42, 123, 2024, 2025, 31415]`.
- Número de ajustes: 100.
- Versão do scikit-learn: `1.9.1`.
- Arquivo de resultados de origem: `model_results.json`.
- Para reproduzir o relatório na raiz do repositório: `python generate_report.py`.

# Questão 4 — Extração de características (texto-base gerado automaticamente)

> Revise, interprete as figuras e complete as conclusões.

## 4.1 Dataframe
1125 linhas (uma por imagem) e 434 colunas de características, mais `id_imagem`, `classe` e `conjunto`.
Máscaras vazias: 0; valores NaN: 0; colunas de variância zero no treino: 0.

| grupo | n_colunas |
|---|---|
| hog | 324 |
| tex | 38 |
| cor | 37 |
| grad | 16 |
| forma | 14 |
| tam | 5 |

## 4.2 Poder discriminativo (ANOVA, treino)
| grupo | F_medio | F_max | n |
|---|---|---|---|
| cor | 62.6 | 119.1 | 37 |
| forma | 328.9 | 1253.7 | 14 |
| grad | 74.7 | 237.8 | 16 |
| hog | 63.9 | 222.0 | 324 |
| tam | 424.6 | 1016.6 | 5 |
| tex | 108.0 | 202.7 | 38 |

Top 10: `forma_hu1` (F=1254), `tam_perimetro` (F=1017), `forma_alongamento` (F=832), `forma_aspecto_caixa` (F=620), `forma_circularidade` (F=501), `forma_excentricidade` (F=436), `tam_eixo_maior` (F=406), `forma_hu2` (F=326), `tam_eixo_menor` (F=296), `forma_solidez` (F=274).
Figuras: `fig_q4_ranking_f.png`, `fig_q4_distribuicoes.png`.

## 4.3 Redundância e estrutura
Pares de características (sem HOG) com |correlação| > 0,95: 13. PCA (2 componentes, sem HOG e sem `tam_`): 36.2% da variância.
Figuras: `fig_q4_correlacao.png`, `fig_q4_pca.png`.

## 4.4 Comparação preliminar de configurações (regressão logística, validação cruzada no treino)
| configuracao | n_caracteristicas | acurácia (%) | F1 macro (%) |
|---|---|---|---|
| referência (classe mais frequente) | 0 | 6.7 ± 0.0 | - |
| C1 cor | 37 | 76.3 ± 3.1 | 76.1 |
| C2 textura | 38 | 91.9 ± 1.6 | 91.8 |
| C3 forma (sem tamanho) | 14 | 86.1 ± 1.9 | 85.7 |
| C4 gradientes/bordas (grad_) | 16 | 74.7 ± 3.8 | 74.4 |
| C5 HOG | 324 | 94.1 ± 1.8 | 94.1 |
| C6 cor + textura | 75 | 95.2 ± 1.8 | 95.2 |
| C7 cor + textura + forma | 89 | 98.6 ± 0.8 | 98.6 |
| C8 cor + textura + forma + gradientes | 105 | 98.3 ± 0.6 | 98.3 |
| C9 C8 + tamanho | 110 | 98.7 ± 0.8 | 98.7 |
| C10 C8 + HOG | 429 | 99.3 ± 0.6 | 99.3 |
| C11 forma + tamanho | 19 | 86.6 ± 2.8 | 86.2 |
| C12 tamanho (só) | 5 | 76.1 ± 2.2 | 75.8 |

Figura: `fig_q4_configuracoes.png`. A avaliação final está na Questão 5.

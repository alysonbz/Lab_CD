# Questão 6 — Ablações (texto-base gerado automaticamente)

> Revise, interprete as figuras e complete as conclusões. Δ em pontos percentuais de F1 macro (variante − base), pareado por dobra.

## Segmentação: máscara × imagem inteira

| configuração | modelo | F1 base (%) | F1 variante (%) | Δ (pp) | ± dp | dobras (a favor/contra) | veredito |
|---|---|---|---|---|---|---|---|
| cor | Regressão logística | 78.9 | 85.9 | 7.0 | 4.6 | 5/0 | melhora |
| cor | SVM (RBF) | 77.9 | 87.1 | 9.2 | 2.9 | 5/0 | melhora |
| textura | Regressão logística | 91.8 | 95.9 | 4.1 | 1.4 | 5/0 | melhora |
| textura | SVM (RBF) | 92.8 | 94.9 | 2.1 | 3.6 | 3/2 | inconclusivo |
| gradientes | Regressão logística | 74.8 | 77.9 | 3.1 | 5.2 | 4/1 | melhora |
| gradientes | SVM (RBF) | 75.3 | 80.0 | 4.6 | 4.5 | 4/1 | melhora |
| HOG | Regressão logística | 94.6 | 93.5 | -1.1 | 2.7 | 1/4 | piora |
| HOG | SVM (RBF) | 96.1 | 92.2 | -3.9 | 3.3 | 1/4 | piora |
| cor + textura | Regressão logística | 95.2 | 97.4 | 2.2 | 2.8 | 4/1 | melhora |
| cor + textura | SVM (RBF) | 95.5 | 96.7 | 1.1 | 1.6 | 3/2 | inconclusivo |
| cor + tex + grad | Regressão logística | 95.5 | 97.9 | 2.4 | 2.2 | 5/0 | melhora |
| cor + tex + grad | SVM (RBF) | 96.1 | 97.7 | 1.6 | 1.3 | 4/1 | melhora |
| cor + tex + grad + HOG | Regressão logística | 99.2 | 98.2 | -1.0 | 1.3 | 1/4 | piora |
| cor + tex + grad + HOG | SVM (RBF) | 98.5 | 96.7 | -1.8 | 0.9 | 0/5 | piora |

## Pecíolo: com × sem

| configuração | modelo | F1 base (%) | F1 variante (%) | Δ (pp) | ± dp | dobras (a favor/contra) | veredito |
|---|---|---|---|---|---|---|---|
| cor | Regressão logística | 78.9 | 78.9 | -0.0 | 0.3 | 2/1 | inconclusivo |
| cor | SVM (RBF) | 77.9 | 77.5 | -0.4 | 0.4 | 1/4 | inconclusivo |
| textura | Regressão logística | 91.8 | 92.1 | 0.2 | 0.3 | 2/1 | inconclusivo |
| textura | SVM (RBF) | 92.8 | 93.1 | 0.4 | 0.9 | 3/2 | inconclusivo |
| gradientes | Regressão logística | 74.8 | 74.9 | 0.0 | 0.0 | 1/1 | inconclusivo |
| gradientes | SVM (RBF) | 75.3 | 75.2 | -0.1 | 0.2 | 1/2 | inconclusivo |
| HOG | Regressão logística | 94.6 | 94.2 | -0.5 | 2.1 | 3/2 | inconclusivo |
| HOG | SVM (RBF) | 96.1 | 94.9 | -1.2 | 1.4 | 1/4 | piora |
| cor + textura | Regressão logística | 95.2 | 95.2 | 0.0 | 0.4 | 2/1 | inconclusivo |
| cor + textura | SVM (RBF) | 95.5 | 95.5 | 0.0 | 0.4 | 3/2 | inconclusivo |
| cor + tex + grad | Regressão logística | 95.5 | 95.6 | 0.1 | 0.3 | 1/0 | inconclusivo |
| cor + tex + grad | SVM (RBF) | 96.1 | 96.2 | 0.1 | 0.2 | 1/0 | inconclusivo |
| cor + tex + grad + HOG | Regressão logística | 99.2 | 98.9 | -0.3 | 0.7 | 2/2 | inconclusivo |
| cor + tex + grad + HOG | SVM (RBF) | 98.5 | 98.9 | 0.4 | 0.4 | 3/0 | inconclusivo |
| forma | Regressão logística | 88.8 | 88.3 | -0.5 | 3.1 | 2/3 | inconclusivo |
| forma | SVM (RBF) | 88.6 | 88.0 | -0.6 | 2.7 | 2/3 | inconclusivo |
| C7 cor + tex + forma | Regressão logística | 98.7 | 98.6 | -0.1 | 0.6 | 2/3 | inconclusivo |
| C7 cor + tex + forma | SVM (RBF) | 98.1 | 98.3 | 0.2 | 0.5 | 4/1 | inconclusivo |
| C8 C7 + gradientes (final) | Regressão logística | 98.8 | 98.3 | -0.4 | 0.5 | 1/4 | inconclusivo |
| C8 C7 + gradientes (final) | SVM (RBF) | 97.8 | 97.7 | -0.1 | 0.7 | 3/2 | inconclusivo |
| C10 C8 + HOG | Regressão logística | 99.3 | 99.0 | -0.3 | 0.7 | 2/2 | inconclusivo |
| C10 C8 + HOG | SVM (RBF) | 98.5 | 98.9 | 0.4 | 0.4 | 3/0 | inconclusivo |

## CLAHE: sem × com

| configuração | modelo | F1 base (%) | F1 variante (%) | Δ (pp) | ± dp | dobras (a favor/contra) | veredito |
|---|---|---|---|---|---|---|---|
| cor | Regressão logística | 78.9 | 83.1 | 4.2 | 3.3 | 4/1 | melhora |
| cor | SVM (RBF) | 77.9 | 82.4 | 4.5 | 2.8 | 5/0 | melhora |
| textura | Regressão logística | 91.8 | 91.4 | -0.4 | 1.1 | 2/3 | inconclusivo |
| textura | SVM (RBF) | 92.8 | 90.9 | -1.9 | 3.7 | 1/4 | piora |
| gradientes | Regressão logística | 74.8 | 73.7 | -1.2 | 2.7 | 1/4 | piora |
| gradientes | SVM (RBF) | 75.3 | 71.6 | -3.7 | 3.6 | 1/4 | piora |
| HOG | Regressão logística | 94.6 | 92.8 | -1.8 | 1.6 | 0/5 | piora |
| HOG | SVM (RBF) | 96.1 | 93.8 | -2.3 | 1.7 | 0/5 | piora |
| cor + textura | Regressão logística | 95.2 | 94.6 | -0.6 | 1.0 | 2/3 | inconclusivo |
| cor + textura | SVM (RBF) | 95.5 | 94.9 | -0.7 | 1.6 | 2/3 | inconclusivo |
| cor + tex + grad | Regressão logística | 95.5 | 95.0 | -0.5 | 1.7 | 2/3 | inconclusivo |
| cor + tex + grad | SVM (RBF) | 96.1 | 95.7 | -0.4 | 1.0 | 2/3 | inconclusivo |
| cor + tex + grad + HOG | Regressão logística | 99.2 | 99.1 | -0.1 | 0.6 | 1/1 | inconclusivo |
| cor + tex + grad + HOG | SVM (RBF) | 98.5 | 98.6 | 0.1 | 0.9 | 3/2 | inconclusivo |
| forma | Regressão logística | 88.8 | 88.8 | 0.0 | 0.0 | 0/0 | inconclusivo |
| forma | SVM (RBF) | 88.6 | 88.6 | 0.0 | 0.0 | 0/0 | inconclusivo |
| C7 cor + tex + forma | Regressão logística | 98.7 | 98.4 | -0.2 | 0.9 | 2/3 | inconclusivo |
| C7 cor + tex + forma | SVM (RBF) | 98.1 | 98.1 | -0.0 | 0.9 | 3/2 | inconclusivo |
| C8 C7 + gradientes (final) | Regressão logística | 98.8 | 98.6 | -0.2 | 0.6 | 1/3 | inconclusivo |
| C8 C7 + gradientes (final) | SVM (RBF) | 97.8 | 98.2 | 0.5 | 0.5 | 5/0 | inconclusivo |
| C10 C8 + HOG | Regressão logística | 99.3 | 99.0 | -0.3 | 0.3 | 0/3 | inconclusivo |
| C10 C8 + HOG | SVM (RBF) | 98.5 | 98.6 | 0.1 | 0.9 | 3/2 | inconclusivo |

## Filtro gaussiano: sem × com

| configuração | modelo | F1 base (%) | F1 variante (%) | Δ (pp) | ± dp | dobras (a favor/contra) | veredito |
|---|---|---|---|---|---|---|---|
| cor | Regressão logística | 78.9 | 75.4 | -3.5 | 2.7 | 1/4 | piora |
| cor | SVM (RBF) | 77.9 | 73.1 | -4.8 | 2.2 | 0/5 | piora |
| textura | Regressão logística | 91.8 | 89.0 | -2.8 | 2.8 | 0/5 | piora |
| textura | SVM (RBF) | 92.8 | 90.1 | -2.7 | 3.3 | 1/4 | piora |
| gradientes | Regressão logística | 74.8 | 65.0 | -9.8 | 5.6 | 1/4 | piora |
| gradientes | SVM (RBF) | 75.3 | 67.4 | -8.0 | 3.0 | 0/5 | piora |
| HOG | Regressão logística | 94.6 | 95.1 | 0.4 | 1.1 | 2/3 | inconclusivo |
| HOG | SVM (RBF) | 96.1 | 95.9 | -0.2 | 0.6 | 1/2 | inconclusivo |
| cor + textura | Regressão logística | 95.2 | 92.8 | -2.4 | 1.2 | 0/5 | piora |
| cor + textura | SVM (RBF) | 95.5 | 93.6 | -1.9 | 2.4 | 1/4 | piora |
| cor + tex + grad | Regressão logística | 95.5 | 94.4 | -1.1 | 0.8 | 0/5 | piora |
| cor + tex + grad | SVM (RBF) | 96.1 | 94.9 | -1.2 | 0.7 | 0/5 | piora |
| cor + tex + grad + HOG | Regressão logística | 99.2 | 98.7 | -0.6 | 0.7 | 1/4 | inconclusivo |
| cor + tex + grad + HOG | SVM (RBF) | 98.5 | 98.3 | -0.1 | 0.9 | 3/2 | inconclusivo |
| forma | Regressão logística | 88.8 | 88.8 | 0.0 | 0.0 | 0/0 | inconclusivo |
| forma | SVM (RBF) | 88.6 | 88.6 | 0.0 | 0.0 | 0/0 | inconclusivo |
| C7 cor + tex + forma | Regressão logística | 98.7 | 98.3 | -0.3 | 1.2 | 2/3 | inconclusivo |
| C7 cor + tex + forma | SVM (RBF) | 98.1 | 97.4 | -0.7 | 1.3 | 1/4 | inconclusivo |
| C8 C7 + gradientes (final) | Regressão logística | 98.8 | 97.9 | -0.9 | 1.1 | 2/3 | inconclusivo |
| C8 C7 + gradientes (final) | SVM (RBF) | 97.8 | 98.0 | 0.2 | 1.0 | 3/2 | inconclusivo |
| C10 C8 + HOG | Regressão logística | 99.3 | 98.8 | -0.6 | 0.8 | 1/3 | inconclusivo |
| C10 C8 + HOG | SVM (RBF) | 98.5 | 98.3 | -0.1 | 0.9 | 3/2 | inconclusivo |

## Resolução: 256 px × 128 px

| configuração | modelo | F1 base (%) | F1 variante (%) | Δ (pp) | ± dp | dobras (a favor/contra) | veredito |
|---|---|---|---|---|---|---|---|
| cor | Regressão logística | 78.9 | 74.8 | -4.1 | 1.8 | 0/5 | piora |
| cor | SVM (RBF) | 77.9 | 72.6 | -5.3 | 2.0 | 0/5 | piora |
| textura | Regressão logística | 91.8 | 86.0 | -5.9 | 2.3 | 0/5 | piora |
| textura | SVM (RBF) | 92.8 | 85.1 | -7.7 | 3.4 | 0/5 | piora |
| gradientes | Regressão logística | 74.8 | 59.7 | -15.2 | 6.1 | 0/5 | piora |
| gradientes | SVM (RBF) | 75.3 | 60.0 | -15.3 | 2.5 | 0/5 | piora |
| HOG | Regressão logística | 94.6 | 93.6 | -1.0 | 1.9 | 1/4 | piora |
| HOG | SVM (RBF) | 96.1 | 95.6 | -0.5 | 1.5 | 1/4 | inconclusivo |
| cor + textura | Regressão logística | 95.2 | 91.7 | -3.5 | 1.8 | 0/5 | piora |
| cor + textura | SVM (RBF) | 95.5 | 92.1 | -3.5 | 0.8 | 0/5 | piora |
| cor + tex + grad | Regressão logística | 95.5 | 92.2 | -3.3 | 1.5 | 0/5 | piora |
| cor + tex + grad | SVM (RBF) | 96.1 | 92.6 | -3.5 | 0.6 | 0/5 | piora |
| cor + tex + grad + HOG | Regressão logística | 99.2 | 98.8 | -0.4 | 1.0 | 2/3 | inconclusivo |
| cor + tex + grad + HOG | SVM (RBF) | 98.5 | 97.8 | -0.7 | 1.1 | 2/3 | inconclusivo |
| forma | Regressão logística | 88.8 | 87.6 | -1.2 | 1.7 | 2/3 | inconclusivo |
| forma | SVM (RBF) | 88.6 | 87.0 | -1.6 | 1.5 | 1/4 | piora |
| C7 cor + tex + forma | Regressão logística | 98.7 | 97.7 | -1.0 | 0.9 | 1/4 | inconclusivo |
| C7 cor + tex + forma | SVM (RBF) | 98.1 | 97.1 | -1.0 | 1.0 | 1/4 | inconclusivo |
| C8 C7 + gradientes (final) | Regressão logística | 98.8 | 97.3 | -1.4 | 1.0 | 0/5 | piora |
| C8 C7 + gradientes (final) | SVM (RBF) | 97.8 | 97.0 | -0.7 | 1.0 | 1/4 | inconclusivo |
| C10 C8 + HOG | Regressão logística | 99.3 | 98.7 | -0.7 | 0.8 | 1/4 | inconclusivo |
| C10 C8 + HOG | SVM (RBF) | 98.5 | 97.8 | -0.7 | 1.1 | 2/3 | inconclusivo |

## Confusões (previsões out-of-fold no treino, modelo final)

| classe_real | classe_prevista | n | pct_da_classe_real |
|---|---|---|---|
| 1 | 3 | 2 | 3.3 |
| 3 | 1 | 1 | 1.7 |
| 4 | 13 | 1 | 1.7 |
| 6 | 12 | 1 | 1.7 |
| 6 | 13 | 1 | 1.7 |
| 8 | 12 | 1 | 1.7 |
| 11 | 9 | 1 | 1.7 |
| 13 | 3 | 1 | 1.7 |
| 13 | 11 | 1 | 1.7 |
| 15 | 9 | 1 | 1.7 |

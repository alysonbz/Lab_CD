# Questão 5 — Classificação (texto-base gerado automaticamente)

> Revise, interprete as figuras e complete as conclusões.

## 5.1 Referência
Classe mais frequente: acurácia de 6.7% na validação cruzada e 6.7% no teste.

## 5.2 Seleção no treino (F1 macro, validação cruzada de 5 dobras com grupos)
| configuracao | KNN | Random Forest | Regressão logística | SVM (RBF) | SVM + PCA (95%) |
|---|---|---|---|---|---|
| C1 cor | 69.8 ± 2.2 | 75.7 ± 1.8 | 78.9 ± 2.6 | 77.9 ± 2.6 | 74.2 ± 2.7 |
| C2 textura | 86.4 ± 3.9 | 85.3 ± 3.2 | 91.8 ± 1.6 | 92.8 ± 2.9 | 89.9 ± 3.7 |
| C3 forma (sem tamanho) | 82.6 ± 1.7 | 88.1 ± 1.2 | 88.8 ± 2.3 | 88.6 ± 1.9 | 84.7 ± 0.4 |
| C5 HOG | 91.6 ± 2.0 | 92.0 ± 2.8 | 94.6 ± 2.1 | 96.1 ± 1.8 | 96.3 ± 1.9 |
| C6 cor + textura | 90.4 ± 2.7 | 91.7 ± 1.6 | 95.2 ± 1.8 | 95.5 ± 1.5 | 94.4 ± 1.5 |
| C7 cor + textura + forma | 95.4 ± 1.4 | 98.0 ± 1.2 | 98.7 ± 0.8 | 98.1 ± 0.3 | 97.1 ± 0.8 |
| C8 C7 + gradientes | 95.9 ± 1.5 | 98.1 ± 1.0 | 98.8 ± 0.7 | 97.8 ± 0.7 | 97.1 ± 0.8 |
| C9 C8 + tamanho | 96.3 ± 1.4 | 98.8 ± 1.2 | 98.8 ± 1.0 | 98.3 ± 0.5 | 97.6 ± 1.1 |
| C10 C8 + HOG | 97.3 ± 1.2 | 98.8 ± 0.7 | 99.3 ± 0.6 | 98.5 ± 0.9 | 98.4 ± 1.0 |
| C13 todas (C10 + tamanho) | 97.4 ± 1.2 | 99.2 ± 0.6 | 99.4 ± 0.7 | 98.5 ± 0.9 | 98.4 ± 1.0 |

Figura: `fig_q5_cv_configuracoes_modelos.png`.
Regra de escolha: entre as combinações a menos de 1 desvio da melhor, a que usa menos características.
Escolhida: **Regressão logística** com **C8 C7 + gradientes** (105 características),
F1 CV = 98.8 ± 0.7%. Parâmetros: `{"clf__C": 10}`.

## 5.3 Avaliação final no teste (225 imagens)
| modelo | configuracao | n_caracteristicas | CV F1 (%) | teste acurácia (%) | teste F1 macro (%) |
|---|---|---|---|---|---|
| Regressão logística | C8 C7 + gradientes | 105 | 98.8 | 98.7 | 98.6 |
| Random Forest | C9 C8 + tamanho | 110 | 98.8 | 97.8 | 97.8 |
| SVM (RBF) | C7 cor + textura + forma | 89 | 98.1 | 97.3 | 97.3 |
| KNN | C9 C8 + tamanho | 110 | 96.3 | 96.9 | 96.9 |
| SVM + PCA (95%) | C9 C8 + tamanho | 110 | 97.6 | 96.9 | 96.9 |

Modelo escolhido: acurácia 98.7% (IC95% bootstrap 96.9–100.0),
F1 macro 98.6% (IC95% 96.9–100.0); 3 erros em 225.
Figuras: `fig_q5_teste_por_modelo.png`, `fig_q5_matriz_confusao.png`, `fig_q5_metricas_por_classe.png`.

## 5.4 Métricas por classe (modelo escolhido)
| classe | precisão (%) | recall (%) | F1 (%) | suporte |
|---|---|---|---|---|
| 1 | 93.8 | 100.0 | 96.8 | 15 |
| 2 | 100.0 | 100.0 | 100.0 | 15 |
| 3 | 100.0 | 100.0 | 100.0 | 15 |
| 4 | 100.0 | 100.0 | 100.0 | 15 |
| 5 | 100.0 | 100.0 | 100.0 | 15 |
| 6 | 93.8 | 100.0 | 96.8 | 15 |
| 7 | 100.0 | 100.0 | 100.0 | 15 |
| 8 | 100.0 | 86.7 | 92.9 | 15 |
| 9 | 100.0 | 100.0 | 100.0 | 15 |
| 10 | 100.0 | 100.0 | 100.0 | 15 |
| 11 | 93.8 | 100.0 | 96.8 | 15 |
| 12 | 100.0 | 100.0 | 100.0 | 15 |
| 13 | 100.0 | 100.0 | 100.0 | 15 |
| 14 | 100.0 | 100.0 | 100.0 | 15 |
| 15 | 100.0 | 93.3 | 96.6 | 15 |

## 5.5 Erros
| id_imagem | classe_real | classe_prevista | erro_em_outros_modelos |
|---|---|---|---|
| l15nr028 | 15 | 11 | KNN, SVM (RBF), SVM + PCA (95%), Random Forest |
| l8nr046 | 8 | 6 | SVM + PCA (95%), Random Forest |
| l8nr064 | 8 | 1 | KNN, SVM (RBF), SVM + PCA (95%), Random Forest |

Figura: `fig_q5_erros.png`.

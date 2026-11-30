#!/usr/bin/env python3
"""
AV2 - PDI | Questão 5: Treinamento e avaliação dos classificadores (Swedish Leaf)

Uso (botão Run do PyCharm, ou no terminal, na raiz do projeto):
    python questao5/classificacao.py
    python questao5/classificacao.py --rapido      # teste rápido (grades menores)

Entradas (todas já existem das questões anteriores)
    questao4/resultados/features.csv
    questao1/resultados/split_treino_teste.csv     (usa a coluna grupo_dup)
    questao2/cache_256/                            (só para mostrar os erros)

O que o script faz
    1. Referência simples: DummyClassifier (classe mais frequente).
    2. Para cada configuração de características (C1..C13) e cada algoritmo
       (regressão logística, KNN, SVM RBF, SVM + PCA, Random Forest) escolhe os
       hiperparâmetros por GridSearchCV com StratifiedGroupKFold (5 dobras, só no TREINO,
       duplicatas exatas sempre na mesma dobra). Padronização e PCA ficam dentro do Pipeline,
       portanto são reajustados só com os dados de treino de cada dobra.
    3. Escolhe a combinação final por regra fixa, usando só a validação cruzada:
       entre as combinações cuja F1 macro está a menos de 1 desvio da melhor, fica a que usa
       MENOS características.
    4. SÓ ENTÃO usa o conjunto de teste, uma única vez: acurácia, precisão, recall e F1 por
       classe, F1 macro, matriz de confusão, IC por bootstrap e análise dos erros.

Saídas em questao5/resultados/
    q5_cv_todas_combinacoes.csv, q5_teste_por_modelo.csv, q5_metricas_por_classe.csv,
    q5_matriz_confusao.csv, q5_erros_teste.csv, q5_pares_confundidos.csv, modelo_final.json,
    resumo_q5.json, relatorio_q5_trechos.md e as figuras fig_q5_*.png
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

CONFIGURACOES = {   # mesmos nomes da Questão 4 (C13 = C10 + tamanho)
    "C1 cor": ["cor_"],
    "C2 textura": ["tex_"],
    "C3 forma (sem tamanho)": ["forma_"],
    "C5 HOG": ["hog_"],
    "C6 cor + textura": ["cor_", "tex_"],
    "C7 cor + textura + forma": ["cor_", "tex_", "forma_"],
    "C8 C7 + gradientes": ["cor_", "tex_", "forma_", "grad_"],
    "C9 C8 + tamanho": ["cor_", "tex_", "forma_", "grad_", "tam_"],
    "C10 C8 + HOG": ["cor_", "tex_", "forma_", "grad_", "hog_"],
    "C13 todas (C10 + tamanho)": ["cor_", "tex_", "forma_", "grad_", "hog_", "tam_"],
}
META = ["id_imagem", "classe", "conjunto", "grupo_dup"]


# ----------------------------------------------------------------------------
# Modelos e grades de hiperparâmetros (tudo dentro de Pipeline)
# ----------------------------------------------------------------------------
def montar_modelos(seed: int, rapido: bool) -> dict:
    """nome -> (Pipeline, grade). Padronização nos modelos sensíveis à escala (LR, KNN, SVM)."""
    def pad():
        return ("pad", StandardScaler())

    m = {
        "Regressão logística": (
            Pipeline([pad(), ("clf", LogisticRegression(max_iter=5000, random_state=seed))]),
            {"clf__C": [0.1, 1] if rapido else [0.01, 0.1, 1, 10]}),
        "KNN": (
            Pipeline([pad(), ("clf", KNeighborsClassifier())]),
            {"clf__n_neighbors": [3, 7] if rapido else [1, 3, 5, 7, 11],
             "clf__weights": ["uniform", "distance"]}),
        "SVM (RBF)": (
            Pipeline([pad(), ("clf", SVC(kernel="rbf", random_state=seed))]),
            {"clf__C": [1, 10] if rapido else [1, 10, 100],
             "clf__gamma": ["scale"] if rapido else ["scale", 0.003, 0.03]}),
        "SVM + PCA (95%)": (
            Pipeline([pad(), ("pca", PCA(n_components=0.95, svd_solver="full", random_state=seed)),
                      ("clf", SVC(kernel="rbf", random_state=seed))]),
            {"clf__C": [1, 10] if rapido else [1, 10, 100]}),
        "Random Forest": (   # árvores não dependem da escala: sem padronização
            Pipeline([("clf", RandomForestClassifier(n_estimators=100 if rapido else 300,
                                                     random_state=seed, n_jobs=1))]),
            {"clf__max_features": ["sqrt", 0.3], "clf__min_samples_leaf": [1, 2]}),
    }
    return m


def colunas(df, prefixos):
    return [c for c in df.columns if c not in META and any(c.startswith(p) for p in prefixos)]


def escolher(tab: pd.DataFrame) -> pd.Series:
    """Regra de seleção (só validação cruzada): dentro de 1 desvio da melhor F1 macro, menos colunas."""
    melhor = tab.loc[tab.cv_f1_macro.idxmax()]
    cand = tab[tab.cv_f1_macro >= melhor.cv_f1_macro - melhor.cv_f1_desvio]
    return cand.sort_values(["n_caracteristicas", "cv_f1_macro"], ascending=[True, False]).iloc[0]


def df_md(df: pd.DataFrame, casas: int = 3) -> str:
    cab = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "|".join(["---"] * len(df.columns)) + "|"
    linhas = []
    for _, r in df.iterrows():
        cel = [f"{v:.{casas}f}" if isinstance(v, (float, np.floating)) else str(v) for v in r.values]
        linhas.append("| " + " | ".join(cel) + " |")
    return "\n".join([cab, sep] + linhas)


def achar_cache(raiz: Path, arg: str):
    if arg:
        return Path(arg)
    for n in ("questao2", "questão2"):
        c = raiz / n / "cache_256"
        if c.is_dir():
            return c
    return None


# ----------------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------------
def fig_heatmap_cv(tab, out):
    p = tab.pivot_table(index="configuracao", columns="modelo", values="cv_f1_macro")
    p = p.reindex(index=[c for c in CONFIGURACOES if c in p.index])
    fig, ax = plt.subplots(figsize=(9.5, 0.5 * len(p) + 2))
    im = ax.imshow(100 * p.values, cmap="viridis", aspect="auto")
    ax.set_xticks(range(p.shape[1]))
    ax.set_xticklabels(p.columns, rotation=20, ha="right", fontsize=9)
    ax.set_yticks(range(p.shape[0]))
    ax.set_yticklabels(p.index, fontsize=9)
    lim = np.nanmin(100 * p.values) + 0.5 * (np.nanmax(100 * p.values) - np.nanmin(100 * p.values))
    for i in range(p.shape[0]):
        for j in range(p.shape[1]):
            v = 100 * p.values[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8,
                    color="w" if v < lim else "k")
    fig.colorbar(im, ax=ax, label="F1 macro (%) — validação cruzada no treino")
    ax.set_title("Configuração de características × algoritmo")
    fig.tight_layout()
    fig.savefig(out / "fig_q5_cv_configuracoes_modelos.png", dpi=140)
    plt.close(fig)


def fig_modelos_teste(t, out):
    fig, ax = plt.subplots(figsize=(8.5, 0.55 * len(t) + 1.6))
    y = np.arange(len(t))[::-1]
    ax.barh(y, 100 * t["teste_f1_macro"], color="#4C78A8")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{m}\n({c})" for m, c in zip(t.modelo, t.configuracao)], fontsize=8)
    for yy, v in zip(y, t["teste_f1_macro"]):
        ax.text(100 * v + 0.4, yy, f"{100 * v:.1f}", va="center", fontsize=8)
    ax.set_xlim(0, 105)
    ax.set_xlabel("F1 macro (%) no conjunto de teste")
    ax.set_title("Avaliação final (configuração escolhida só pela validação cruzada)")
    fig.tight_layout()
    fig.savefig(out / "fig_q5_teste_por_modelo.png", dpi=140)
    plt.close(fig)


def fig_matriz(cm, classes, out, titulo):
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                        color="w" if norm[i, j] > 0.5 else "k")
    ax.set_xlabel("Classe prevista")
    ax.set_ylabel("Classe real")
    ax.set_title(titulo)
    fig.colorbar(im, ax=ax, label="proporção da classe real")
    fig.tight_layout()
    fig.savefig(out / "fig_q5_matriz_confusao.png", dpi=140)
    plt.close(fig)


def fig_f1_classes(met, out):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(met))
    ax.bar(x - 0.2, 100 * met.precisao, 0.4, label="precisão", color="#4C78A8")
    ax.bar(x + 0.2, 100 * met.recall, 0.4, label="recall", color="#F58518")
    ax.plot(x, 100 * met.f1, "k.", label="F1")
    ax.set_xticks(x)
    ax.set_xticklabels(met.classe)
    ax.set_ylim(min(80, 100 * min(met.precisao.min(), met.recall.min()) - 5), 101)
    ax.set_xlabel("Classe")
    ax.set_ylabel("%")
    ax.legend(ncol=3, fontsize=8, loc="lower center")
    ax.set_title("Desempenho por classe no teste")
    fig.tight_layout()
    fig.savefig(out / "fig_q5_metricas_por_classe.png", dpi=140)
    plt.close(fig)


def fig_erros(erros, cache, out, max_n=20):
    if cache is None or erros.empty:
        return
    idx = {p.stem: p for p in Path(cache).rglob("*.png")}
    erros = erros.head(max_n)
    n = len(erros)
    cols = min(5, n)
    linhas = int(np.ceil(n / cols))
    fig, ax = plt.subplots(linhas, cols, figsize=(3.0 * cols, 3.3 * linhas), squeeze=False)
    for a in ax.ravel():
        a.axis("off")
    for a, r in zip(ax.ravel(), erros.itertuples()):
        if r.id_imagem in idx:
            with Image.open(idx[r.id_imagem]) as im:
                a.imshow(np.asarray(im.convert("RGB")))
        a.set_title(f"{r.id_imagem}\nreal {r.classe_real} → prev. {r.classe_prevista}", fontsize=9)
    fig.suptitle("Imagens do teste classificadas incorretamente (cache 256 px)")
    fig.tight_layout()
    fig.savefig(out / "fig_q5_erros.png", dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Principal
# ----------------------------------------------------------------------------
def main():
    base = Path(__file__).resolve().parent
    raiz = base.parent
    ap = argparse.ArgumentParser(description="AV2 PDI - Q5: classificação")
    ap.add_argument("--features", default=str(raiz / "questao4" / "resultados" / "features.csv"))
    ap.add_argument("--split", default=str(raiz / "questao1" / "resultados" / "split_treino_teste.csv"))
    ap.add_argument("--cache", default="")
    ap.add_argument("--out", default=str(base / "resultados"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rapido", action="store_true", help="grades menores, só para testar")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    df = pd.read_csv(args.features)
    sp = pd.read_csv(args.split)
    if "grupo_dup" not in sp.columns:
        raise SystemExit(f"O split não tem a coluna grupo_dup. Colunas: {list(sp.columns)}")
    df = df.merge(sp[["id_imagem", "grupo_dup"]], on="id_imagem", how="left")
    if df["grupo_dup"].isna().any():
        raise SystemExit("Há imagens do features.csv sem grupo_dup no split.")
    df["classe"] = df["classe"].astype(str)
    classes = sorted(df["classe"].unique(), key=lambda c: (len(c), c))
    tr = df[df.conjunto == "treino"].reset_index(drop=True)
    te = df[df.conjunto == "teste"].reset_index(drop=True)
    y_tr, y_te = tr["classe"].values, te["classe"].values
    print(f"treino: {len(tr)} | teste: {len(te)} | classes: {len(classes)} | "
          f"características: {len(colunas(df, ['cor_', 'tex_', 'forma_', 'tam_', 'grad_', 'hog_']))}")

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    dobras = list(cv.split(np.zeros(len(tr)), y_tr, tr["grupo_dup"].values))   # mesmas dobras p/ todos

    # ---------------- referência
    d = cross_validate(DummyClassifier(strategy="most_frequent"), np.zeros((len(tr), 1)), y_tr, cv=dobras,
                       scoring=["accuracy", "f1_macro"])
    dummy = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(tr), 1)), y_tr)
    p_d = dummy.predict(np.zeros((len(te), 1)))
    ref = {"cv_acuracia": float(d["test_accuracy"].mean()), "cv_f1_macro": float(d["test_f1_macro"].mean()),
           "teste_acuracia": float(accuracy_score(y_te, p_d)),
           "teste_f1_macro": float(f1_score(y_te, p_d, average="macro", labels=classes, zero_division=0)),
           "classe_mais_frequente": str(dummy.classes_[0])}
    print(f"[ref] mais frequente: CV acc={100 * ref['cv_acuracia']:.1f}%")

    # ---------------- seleção (só treino)
    modelos = montar_modelos(args.seed, args.rapido)
    linhas, grids = [], {}
    total = len(CONFIGURACOES) * len(modelos)
    k = 0
    for cfg, pref in CONFIGURACOES.items():
        cols = colunas(tr, pref)
        X = tr[cols].values.astype(float)
        for nome, (pipe, grade) in modelos.items():
            k += 1
            gs = GridSearchCV(pipe, grade, cv=dobras, scoring={"f1_macro": "f1_macro", "accuracy": "accuracy"},
                              refit="f1_macro", n_jobs=-1)
            gs.fit(X, y_tr)
            b = gs.best_index_
            grids[(cfg, nome)] = gs
            linhas.append({"configuracao": cfg, "modelo": nome, "n_caracteristicas": len(cols),
                           "cv_f1_macro": gs.cv_results_["mean_test_f1_macro"][b],
                           "cv_f1_desvio": gs.cv_results_["std_test_f1_macro"][b],
                           "cv_acuracia": gs.cv_results_["mean_test_accuracy"][b],
                           "melhores_params": json.dumps({kk: (vv if isinstance(vv, (int, float, str)) else str(vv))
                                                          for kk, vv in gs.best_params_.items()})})
            print(f"[{k}/{total}] {cfg:28s} {nome:20s} F1 CV={100 * linhas[-1]['cv_f1_macro']:.1f}%  "
                  f"({time.time() - t0:.0f}s)", flush=True)
    tab = pd.DataFrame(linhas)
    tab.to_csv(out / "q5_cv_todas_combinacoes.csv", index=False)
    fig_heatmap_cv(tab, out)

    # ---------------- escolha final (regra fixa, sem olhar o teste)
    por_modelo = [escolher(tab[tab.modelo == m]) for m in modelos]
    final = escolher(tab)
    print(f"\nEscolha final (validação cruzada): {final.modelo} com {final.configuracao} "
          f"({final.n_caracteristicas} características)")

    # ---------------- avaliação no teste (uma única vez)
    rows = []
    preds = {}
    for r in por_modelo:
        cols = colunas(tr, CONFIGURACOES[r.configuracao])
        est = grids[(r.configuracao, r.modelo)].best_estimator_
        p = est.predict(te[cols].values.astype(float))
        preds[r.modelo] = p
        rows.append({"modelo": r.modelo, "configuracao": r.configuracao, "n_caracteristicas": r.n_caracteristicas,
                     "cv_f1_macro": r.cv_f1_macro, "teste_acuracia": accuracy_score(y_te, p),
                     "teste_f1_macro": f1_score(y_te, p, average="macro", labels=classes, zero_division=0),
                     "escolhido": bool(r.modelo == final.modelo)})
    tt = pd.DataFrame(rows).sort_values("teste_f1_macro", ascending=False)
    tt.to_csv(out / "q5_teste_por_modelo.csv", index=False)
    fig_modelos_teste(tt, out)

    p_fin = preds[final.modelo]
    pr, rc, f1c, sup = precision_recall_fscore_support(y_te, p_fin, labels=classes, zero_division=0)
    met = pd.DataFrame({"classe": classes, "precisao": pr, "recall": rc, "f1": f1c, "suporte": sup})
    met.to_csv(out / "q5_metricas_por_classe.csv", index=False)
    cm = confusion_matrix(y_te, p_fin, labels=classes)
    pd.DataFrame(cm, index=[f"real_{c}" for c in classes], columns=[f"prev_{c}" for c in classes]) \
        .to_csv(out / "q5_matriz_confusao.csv")
    fig_matriz(cm, classes, out, f"Matriz de confusão no teste — {final.modelo}, {final.configuracao}")
    fig_f1_classes(met, out)

    acc = accuracy_score(y_te, p_fin)
    f1m = f1_score(y_te, p_fin, average="macro", labels=classes, zero_division=0)
    rng = np.random.default_rng(args.seed)
    ba, bf = [], []
    for _ in range(1000):
        i = rng.integers(0, len(y_te), len(y_te))
        ba.append(accuracy_score(y_te[i], p_fin[i]))
        bf.append(f1_score(y_te[i], p_fin[i], average="macro", labels=classes, zero_division=0))
    ic_a, ic_f = np.percentile(ba, [2.5, 97.5]), np.percentile(bf, [2.5, 97.5])

    # ---------------- erros
    m_err = y_te != p_fin
    erros = pd.DataFrame({"id_imagem": te.id_imagem[m_err], "classe_real": y_te[m_err],
                          "classe_prevista": p_fin[m_err]})
    erros["erro_em_outros_modelos"] = [
        ", ".join(m for m in preds if m != final.modelo and preds[m][i] != y_te[i]) or "nenhum"
        for i in np.where(m_err)[0]]
    erros.to_csv(out / "q5_erros_teste.csv", index=False)
    pares = (erros.groupby(["classe_real", "classe_prevista"]).size().reset_index(name="n")
             .sort_values("n", ascending=False))
    pares.to_csv(out / "q5_pares_confundidos.csv", index=False)
    cache = achar_cache(raiz, args.cache)
    fig_erros(erros, cache, out)

    # ---------------- saídas para a Q6 e relatório
    modelo_final = {"configuracao": final.configuracao, "modelo": final.modelo,
                    "prefixos": CONFIGURACOES[final.configuracao],
                    "melhores_params": json.loads(final.melhores_params), "seed": args.seed}
    (out / "modelo_final.json").write_text(json.dumps(modelo_final, indent=2, ensure_ascii=False), encoding="utf-8")
    resumo = {
        "treino": len(tr), "teste": len(te), "referencia_classe_mais_frequente": ref,
        "escolha_final": {"modelo": final.modelo, "configuracao": final.configuracao,
                          "n_caracteristicas": int(final.n_caracteristicas),
                          "cv_f1_macro": float(final.cv_f1_macro), "cv_f1_desvio": float(final.cv_f1_desvio),
                          "melhores_params": json.loads(final.melhores_params)},
        "teste_final": {"acuracia": float(acc), "f1_macro": float(f1m), "erros": int(m_err.sum()),
                        "ic95_acuracia": [float(x) for x in ic_a], "ic95_f1_macro": [float(x) for x in ic_f]},
        "classes_com_menor_f1": met.sort_values("f1").head(3)[["classe", "f1"]].round(3).to_dict(orient="records"),
        "pares_mais_confundidos": pares.head(5).to_dict(orient="records"),
        "tempo_s": round(time.time() - t0),
    }
    (out / "resumo_q5.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")

    piv = tab.assign(v=[f"{100 * a:.1f} ± {100 * s:.1f}" for a, s in zip(tab.cv_f1_macro, tab.cv_f1_desvio)]) \
        .pivot_table(index="configuracao", columns="modelo", values="v", aggfunc="first")
    piv = piv.reindex([c for c in CONFIGURACOES if c in piv.index]).reset_index()
    tt_md = tt.assign(**{"CV F1 (%)": 100 * tt.cv_f1_macro, "teste acurácia (%)": 100 * tt.teste_acuracia,
                         "teste F1 macro (%)": 100 * tt.teste_f1_macro})[
        ["modelo", "configuracao", "n_caracteristicas", "CV F1 (%)", "teste acurácia (%)", "teste F1 macro (%)"]]
    met_md = met.assign(**{"precisão (%)": 100 * met.precisao, "recall (%)": 100 * met.recall,
                           "F1 (%)": 100 * met.f1})[["classe", "precisão (%)", "recall (%)", "F1 (%)", "suporte"]]
    md = f"""# Questão 5 — Classificação (texto-base gerado automaticamente)

> Revise, interprete as figuras e complete as conclusões.

## 5.1 Referência
Classe mais frequente: acurácia de {100 * ref['cv_acuracia']:.1f}% na validação cruzada e {100 * ref['teste_acuracia']:.1f}% no teste.

## 5.2 Seleção no treino (F1 macro, validação cruzada de 5 dobras com grupos)
{df_md(piv)}

Figura: `fig_q5_cv_configuracoes_modelos.png`.
Regra de escolha: entre as combinações a menos de 1 desvio da melhor, a que usa menos características.
Escolhida: **{final.modelo}** com **{final.configuracao}** ({int(final.n_caracteristicas)} características),
F1 CV = {100 * final.cv_f1_macro:.1f} ± {100 * final.cv_f1_desvio:.1f}%. Parâmetros: `{final.melhores_params}`.

## 5.3 Avaliação final no teste ({len(te)} imagens)
{df_md(tt_md, 1)}

Modelo escolhido: acurácia {100 * acc:.1f}% (IC95% bootstrap {100 * ic_a[0]:.1f}–{100 * ic_a[1]:.1f}),
F1 macro {100 * f1m:.1f}% (IC95% {100 * ic_f[0]:.1f}–{100 * ic_f[1]:.1f}); {int(m_err.sum())} erros em {len(te)}.
Figuras: `fig_q5_teste_por_modelo.png`, `fig_q5_matriz_confusao.png`, `fig_q5_metricas_por_classe.png`.

## 5.4 Métricas por classe (modelo escolhido)
{df_md(met_md, 1)}

## 5.5 Erros
{df_md(erros.reset_index(drop=True), 1) if len(erros) else 'Nenhum erro no teste.'}

Figura: `fig_q5_erros.png`.
"""
    (out / "relatorio_q5_trechos.md").write_text(md, encoding="utf-8")
    print(f"\nTeste: acurácia {100 * acc:.1f}% | F1 macro {100 * f1m:.1f}% | erros {int(m_err.sum())}/{len(te)}")
    print(f"Concluído em {time.time() - t0:.0f}s. Resultados em: {out.resolve()}")


if __name__ == "__main__":
    main()

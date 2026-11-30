#!/usr/bin/env python3
"""
AV2 - PDI | Questão 6: Análise dos resultados — ablações do pipeline (Swedish Leaf)

Uso (botão Run do PyCharm, ou no terminal, na raiz do projeto):
    python questao6/ablacoes.py
    python questao6/ablacoes.py --rapido        # teste rápido (grades menores)

Pergunta que o script responde: o que cada decisão do pipeline acrescentou ao desempenho?
Cada fator é removido/alterado UMA vez, mantendo o resto igual, e comparado à versão base
(a que foi adotada: máscara de Otsu, com pecíolo, sem CLAHE, 256 px, sem filtro de ruído).

    Fator (Questão)                Variante comparada com a base
    Segmentação (Q3)               características da imagem inteira, sem máscara
    Pecíolo (Q3)                   máscara sem pecíolo (abertura morfológica)
    CLAHE (Q2)                     CLAHE antes de extrair
    Filtro de ruído (Q2)           filtro gaussiano (sigma = 1) antes de extrair
    Resolução (Q2)                 128 px em vez de 256 px

Entradas (já existem das questões anteriores)
    questao4/resultados/features.csv, features_sem_peciolo.csv, features_clahe.csv
    questao1/resultados/split_treino_teste.csv   (coluna grupo_dup)
    questao2/cache_256/ e questao3/mascaras_256/ (para gerar as 3 variantes que faltam:
        sem máscara, gaussiano e 128 px; ficam em questao6/dados/ e só são geradas uma vez,
        ~3 min cada)
    questao4/extracao_caracteristicas.py e questao5/classificacao.py (reaproveita as funções)

Como as comparações são feitas
    * Os mesmos 900 exemplos de treino, as mesmas dobras (StratifiedGroupKFold, seed 42, como na Q5)
      e os mesmos dois classificadores (regressão logística e SVM RBF, C/gamma escolhidos em
      cada variante só com o treino).
    * Como com todas as características a acurácia satura (~99%), cada fator é medido também em
      GRUPOS ISOLADOS (cor, textura, gradientes, HOG, forma) e em combinações menores.
    * A comparação principal é a F1 macro da validação cruzada no treino, pareada por dobra.
      Veredito: "melhora"/"piora" só se a diferença for >= 1 ponto e tiver o mesmo sinal em pelo
      menos 4 das 5 dobras; caso contrário "inconclusivo" (1 ponto ~ 9 imagens de treino).
    * O teste é mostrado como informação complementar; nenhuma decisão do pipeline é alterada por ele.
    * Para as classes: previsões "out-of-fold" no treino (900 imagens), que têm bem mais erros para
      analisar do que as poucas falhas do teste.

Saídas em questao6/resultados/
    q6_ablacoes.csv, q6_comparacoes_pareadas.csv, q6_f1_por_classe_oof.csv, q6_confusoes_oof.csv,
    resumo_q6.json, relatorio_q6_trechos.md e fig_q6_*.png
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent
RAIZ = BASE.parent
sys.path.insert(0, str(RAIZ / "questao4"))
sys.path.insert(0, str(RAIZ / "questao5"))
import extracao_caracteristicas as q4   # noqa: E402  (funções de extração da Q4)
import classificacao as q5              # noqa: E402  (modelos e grades da Q5)

MODELOS_USADOS = ("Regressão logística", "SVM (RBF)")
CONFIGS = {   # nome -> (prefixos, exige máscara)
    "cor": (["cor_"], False),
    "textura": (["tex_"], False),
    "gradientes": (["grad_"], False),
    "HOG": (["hog_"], False),
    "cor + textura": (["cor_", "tex_"], False),
    "cor + tex + grad": (["cor_", "tex_", "grad_"], False),
    "cor + tex + grad + HOG": (["cor_", "tex_", "grad_", "hog_"], False),
    "forma": (["forma_"], True),
    "C7 cor + tex + forma": (["cor_", "tex_", "forma_"], True),
    "C8 C7 + gradientes (final)": (["cor_", "tex_", "forma_", "grad_"], True),
    "C10 C8 + HOG": (["cor_", "tex_", "forma_", "grad_", "hog_"], True),
}
CONFIG_FINAL = "C8 C7 + gradientes (final)"
CONFIG_SEM_FORMA = "cor + tex + grad"
FATORES = [   # (rótulo, variante)
    ("Segmentação: máscara × imagem inteira", "sem_mascara"),
    ("Pecíolo: com × sem", "sem_peciolo"),
    ("CLAHE: sem × com", "clahe"),
    ("Filtro gaussiano: sem × com", "gauss"),
    ("Resolução: 256 px × 128 px", "res128"),
]


# ----------------------------------------------------------------------------
# Variantes extras (usam a mesma função de extração da Q4)
# ----------------------------------------------------------------------------
def v_sem_mascara(img, mask):
    return img, np.ones_like(mask)


def v_gauss(img, mask):
    return cv2.GaussianBlur(img, (0, 0), 1.0), mask


def v_res128(img, mask):
    h, w = mask.shape
    return (cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA),
            cv2.resize(mask, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST))


def gerar_variante(nome, fn, meta, cache, masc, pasta):
    destino = pasta / f"features_{nome}.csv"
    if destino.exists():
        print(f"      {destino.name} já existe, reaproveitando")
        return destino
    imgs = {p.stem: p for p in Path(cache).rglob("*.png")}
    mks = {p.stem: p for p in Path(masc).rglob("*.png")}
    t0 = time.time()
    linhas = []
    for k, r in enumerate(meta.itertuples(), 1):
        img, mask = fn(q4.carregar_rgb(imgs[r.id_imagem]), q4.carregar_mascara(mks[r.id_imagem]))
        f = {"id_imagem": r.id_imagem, "classe": r.classe, "conjunto": r.conjunto}
        f.update(q4.extrair(img, mask))
        linhas.append(f)
        if k % 50 == 0 or k == len(meta):
            print(f"      {nome}: {k}/{len(meta)} ({time.time() - t0:.0f}s)", end="\r", flush=True)
    print()
    pd.DataFrame(linhas).to_csv(destino, index=False)
    return destino


# ----------------------------------------------------------------------------
# Avaliação
# ----------------------------------------------------------------------------
def veredito(dif):
    m = dif.mean()
    if m >= 0.01 and (dif > 0).sum() >= 4:
        return "melhora"
    if m <= -0.01 and (dif < 0).sum() >= 4:
        return "piora"
    return "inconclusivo"


def df_md(df, casas=1):
    cab = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "|".join(["---"] * len(df.columns)) + "|"
    linhas = []
    for _, r in df.iterrows():
        cel = [f"{v:.{casas}f}" if isinstance(v, (float, np.floating)) else str(v) for v in r.values]
        linhas.append("| " + " | ".join(cel) + " |")
    return "\n".join([cab, sep] + linhas)


def main():
    ap = argparse.ArgumentParser(description="AV2 PDI - Q6: ablações")
    ap.add_argument("--dados-q4", default=str(RAIZ / "questao4" / "resultados"))
    ap.add_argument("--split", default=str(RAIZ / "questao1" / "resultados" / "split_treino_teste.csv"))
    ap.add_argument("--out", default=str(BASE / "resultados"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rapido", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pasta_dados = BASE / "dados"
    pasta_dados.mkdir(exist_ok=True)
    q4dir = Path(args.dados_q4)
    t0 = time.time()

    # ---- dados base
    base = pd.read_csv(q4dir / "features.csv")
    sp = pd.read_csv(args.split)
    base = base.merge(sp[["id_imagem", "grupo_dup"]], on="id_imagem", how="left")
    base["classe"] = base["classe"].astype(str)
    meta = base[["id_imagem", "classe", "conjunto"]]
    classes = sorted(base["classe"].unique(), key=lambda c: (len(c), c))
    itr = np.where(base.conjunto == "treino")[0]
    ite = np.where(base.conjunto == "teste")[0]
    y_tr, y_te = base["classe"].values[itr], base["classe"].values[ite]
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    dobras = list(cv.split(np.zeros(len(itr)), y_tr, base["grupo_dup"].values[itr]))

    # ---- variantes
    arquivos = {"base": q4dir / "features.csv", "sem_peciolo": q4dir / "features_sem_peciolo.csv",
                "clahe": q4dir / "features_clahe.csv"}
    faltam = [n for n, p in arquivos.items() if not p.exists()]
    if faltam:
        raise SystemExit(f"Faltam dataframes da Q4: {faltam}. Rode as ablações da Q4 antes.")
    cache = q4.achar_pasta(RAIZ, "", ("questao2", "questão2"), "cache_256")
    masc = q4.achar_pasta(RAIZ, "", ("questao3", "questão3"), "mascaras_256")
    print("[1/3] Gerando variantes extras (só na primeira execução)...")
    for nome, fn in (("sem_mascara", v_sem_mascara), ("gauss", v_gauss), ("res128", v_res128)):
        if (pasta_dados / f"features_{nome}.csv").exists() or (cache and masc):
            arquivos[nome] = gerar_variante(nome, fn, meta, cache, masc, pasta_dados)
        else:
            raise SystemExit("cache_256 / mascaras_256 não encontrados para gerar as variantes extras.")
    dados = {}
    for nome, p in arquivos.items():
        d = pd.read_csv(p).set_index("id_imagem").loc[base.id_imagem].reset_index()
        dados[nome] = d

    # ---- modelos
    todos = q5.montar_modelos(args.seed, args.rapido)
    modelos = {k: todos[k] for k in MODELOS_USADOS}

    print("[2/3] Avaliando variantes (validação cruzada no treino)...")
    linhas, folds, oof = [], {}, {}
    n_total = sum(len([c for c, (_, req) in CONFIGS.items() if not (req and v == "sem_mascara")])
                  for v in dados) * len(modelos)
    k = 0
    for var, d in dados.items():
        for cfg, (pref, exige) in CONFIGS.items():
            if exige and var == "sem_mascara":
                continue
            cols = q5.colunas(d, pref)
            X = d[cols].values.astype(float)
            Xtr, Xte = X[itr], X[ite]
            for mn, (pipe, grade) in modelos.items():
                k += 1
                gs = GridSearchCV(clone(pipe), grade, cv=dobras, scoring="f1_macro", n_jobs=-1)
                gs.fit(Xtr, y_tr)
                b = gs.best_index_
                fs = np.array([gs.cv_results_[f"split{i}_test_score"][b] for i in range(5)])
                folds[(var, cfg, mn)] = fs
                p = gs.best_estimator_.predict(Xte)
                linhas.append({"variante": var, "configuracao": cfg, "modelo": mn, "n_caracteristicas": len(cols),
                               "cv_f1_macro": fs.mean(), "cv_f1_desvio": fs.std(ddof=1),
                               "teste_acuracia": accuracy_score(y_te, p),
                               "teste_f1_macro": f1_score(y_te, p, average="macro", labels=classes, zero_division=0)})
                if mn == "Regressão logística" and cfg in (CONFIG_FINAL, CONFIG_SEM_FORMA):
                    oof[(var, cfg)] = cross_val_predict(clone(gs.best_estimator_), Xtr, y_tr, cv=dobras, n_jobs=-1)
                print(f"      [{k}/{n_total}] {var:12s} {cfg:28s} {mn:20s} F1 CV={100 * fs.mean():.1f}%"
                      f"  ({time.time() - t0:.0f}s)", end="\r", flush=True)
    print()
    tab = pd.DataFrame(linhas)
    tab.to_csv(out / "q6_ablacoes.csv", index=False)

    # ---- comparações pareadas com a base
    comp = []
    for rot, var in FATORES:
        for (v, cfg, mn), fs in folds.items():
            if v != var:
                continue
            fb = folds[("base", cfg, mn)]
            dif = fs - fb
            tb = tab[(tab.variante == "base") & (tab.configuracao == cfg) & (tab.modelo == mn)].iloc[0]
            tv = tab[(tab.variante == var) & (tab.configuracao == cfg) & (tab.modelo == mn)].iloc[0]
            comp.append({"fator": rot, "variante": var, "configuracao": cfg, "modelo": mn,
                         "cv_f1_base": fb.mean(), "cv_f1_variante": fs.mean(), "delta_pp": 100 * dif.mean(),
                         "dp_delta_pp": 100 * dif.std(ddof=1), "dobras_a_favor_da_variante": int((dif > 0).sum()),
                         "dobras_contra": int((dif < 0).sum()), "veredito": veredito(dif),
                         "teste_f1_base": tb.teste_f1_macro, "teste_f1_variante": tv.teste_f1_macro})
    comp = pd.DataFrame(comp)
    comp.to_csv(out / "q6_comparacoes_pareadas.csv", index=False)

    # ---- por classe (previsões out-of-fold no treino)
    def f1_classes(y, p):
        return f1_score(y, p, average=None, labels=classes, zero_division=0)

    pc = []
    for (var, cfg), p in oof.items():
        for c, v in zip(classes, f1_classes(y_tr, p)):
            pc.append({"variante": var, "configuracao": cfg, "classe": c, "f1_oof": v})
    pc = pd.DataFrame(pc)
    pc.to_csv(out / "q6_f1_por_classe_oof.csv", index=False)

    p_base = oof[("base", CONFIG_FINAL)]
    cm = confusion_matrix(y_tr, p_base, labels=classes)
    off = [(classes[i], classes[j], int(cm[i, j])) for i in range(len(classes)) for j in range(len(classes))
           if i != j and cm[i, j] > 0]
    conf = pd.DataFrame(off, columns=["classe_real", "classe_prevista", "n"]).sort_values("n", ascending=False)
    conf["pct_da_classe_real"] = [100 * n / (y_tr == c).sum() for c, n in zip(conf.classe_real, conf.n)]
    conf.to_csv(out / "q6_confusoes_oof.csv", index=False)

    print("[3/3] Figuras e relatório...")
    fig_delta(comp, out)
    fig_classes(pc, classes, out)
    fig_confusao(cm, classes, out)

    # ---- resumo e texto-base
    fin = tab[(tab.configuracao == CONFIG_FINAL) & (tab.variante == "base")]
    res = {"treino": int(len(itr)), "teste": int(len(ite)), "tempo_s": round(time.time() - t0),
           "base_config_final": fin[["modelo", "cv_f1_macro", "cv_f1_desvio", "teste_acuracia",
                                     "teste_f1_macro"]].round(4).to_dict(orient="records"),
           "veredito_por_fator": {rot: comp[comp.variante == v].groupby("veredito").size().to_dict()
                                  for rot, v in FATORES},
           "confusoes_oof_top5": conf.head(5).round(2).to_dict(orient="records"),
           "acuracia_oof_base_c8_lr": float(accuracy_score(y_tr, p_base))}
    (out / "resumo_q6.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    md = ["# Questão 6 — Ablações (texto-base gerado automaticamente)\n",
          "> Revise, interprete as figuras e complete as conclusões. Δ em pontos percentuais de F1 macro "
          "(variante − base), pareado por dobra.\n"]
    for rot, var in FATORES:
        c = comp[comp.variante == var]
        t = pd.DataFrame({"configuração": c.configuracao, "modelo": c.modelo,
                          "F1 base (%)": 100 * c.cv_f1_base, "F1 variante (%)": 100 * c.cv_f1_variante,
                          "Δ (pp)": c.delta_pp, "± dp": c.dp_delta_pp,
                          "dobras (a favor/contra)": [f"{a}/{b}" for a, b in zip(c.dobras_a_favor_da_variante, c.dobras_contra)],
                          "veredito": c.veredito})
        md += [f"## {rot}\n", df_md(t), ""]
    md += ["## Confusões (previsões out-of-fold no treino, modelo final)\n",
           df_md(conf.head(10), 1), ""]
    (out / "relatorio_q6_trechos.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nConcluído em {time.time() - t0:.0f}s. Resultados em: {out.resolve()}")


# ----------------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------------
def fig_delta(comp, out):
    fig, axs = plt.subplots(2, 3, figsize=(16, 9), sharex=False)
    marc = {"Regressão logística": ("o", "#4C78A8"), "SVM (RBF)": ("s", "#F58518")}
    for ax, (rot, var) in zip(axs.ravel(), FATORES):
        c = comp[comp.variante == var]
        cfgs = [k for k in CONFIGS if k in set(c.configuracao)]
        ax.axvspan(-1, 1, color="0.9", zorder=0)
        ax.axvline(0, color="k", lw=0.8)
        for mn, (m, cor) in marc.items():
            cc = c[c.modelo == mn].set_index("configuracao").reindex(cfgs)
            ax.errorbar(cc.delta_pp, np.arange(len(cfgs)) + (0.12 if m == "s" else -0.12), xerr=cc.dp_delta_pp,
                        fmt=m, color=cor, label=mn, capsize=2, ms=5)
        ax.set_yticks(range(len(cfgs)))
        ax.set_yticklabels(cfgs, fontsize=8)
        ax.invert_yaxis()
        ax.set_title(rot, fontsize=10)
        ax.set_xlabel("Δ F1 macro (pp), variante − base")
    axs.ravel()[-1].axis("off")
    axs.ravel()[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Efeito de cada decisão do pipeline (barras: desvio das diferenças entre dobras; faixa cinza: ±1 pp)")
    fig.tight_layout()
    fig.savefig(out / "fig_q6_delta_ablacoes.png", dpi=140)
    plt.close(fig)


def fig_classes(pc, classes, out):
    fig, axs = plt.subplots(2, 1, figsize=(11, 6.5))
    for ax, cfg, vars_ in ((axs[0], CONFIG_FINAL, ["sem_peciolo", "clahe", "gauss", "res128"]),
                           (axs[1], CONFIG_SEM_FORMA, ["sem_mascara"])):
        b = pc[(pc.variante == "base") & (pc.configuracao == cfg)].set_index("classe").reindex(classes).f1_oof
        M = []
        for v in vars_:
            x = pc[(pc.variante == v) & (pc.configuracao == cfg)].set_index("classe").reindex(classes).f1_oof
            M.append(100 * (x.values - b.values))
        M = np.array(M)
        lim = max(5, np.nanmax(np.abs(M)))
        im = ax.imshow(M, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels(classes)
        ax.set_yticks(range(len(vars_)))
        ax.set_yticklabels(vars_)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=7)
        ax.set_title(f"Δ F1 por classe vs. base — {cfg}", fontsize=10)
        fig.colorbar(im, ax=ax, label="pp")
    axs[1].set_xlabel("Classe")
    fig.tight_layout()
    fig.savefig(out / "fig_q6_f1_por_classe_delta.png", dpi=140)
    plt.close(fig)


def fig_confusao(cm, classes, out):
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
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7,
                        color="w" if norm[i, j] > 0.5 else "k")
    ax.set_xlabel("Classe prevista")
    ax.set_ylabel("Classe real")
    ax.set_title("Matriz de confusão out-of-fold no treino (900 imagens) — modelo final")
    fig.colorbar(im, ax=ax, label="proporção da classe real")
    fig.tight_layout()
    fig.savefig(out / "fig_q6_matriz_confusao_oof.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
AV2 - PDI | Questão 4: Extração de características e construção do dataframe (Swedish Leaf)

Uso (na raiz do projeto, com o .venv ativo):
    python questao4/extracao_caracteristicas.py

Entradas
    questao2/cache_256/        imagens pré-processadas (Questão 2)
    questao3/mascaras_256/     máscaras da folha (Questão 3)
    questao1/resultados/split_treino_teste.csv

Dataframe gerado (questao4/resultados/features.csv)
    1 linha por imagem; colunas:  id_imagem | classe | conjunto | <características...>
    O identificador, a classe e o conjunto NÃO são características (não entram no classificador).

Grupos de características (prefixo da coluna) — todas calculadas SOMENTE sobre a folha:
    cor_     média/desvio em RGB e Lab, histogramas de H, S e V          (cor)
    tex_     LBP uniforme (P=8,R=1 e P=16,R=2) e GLCM (contraste, dissimilaridade,
             homogeneidade, energia, correlação; distâncias 1 e 3)         (textura)
    forma_   extent, solidez, excentricidade, circularidade, aspecto, alongamento,
             nº de componentes e 7 momentos de Hu (log)                    (forma sem tamanho)
    tam_     área, perímetro, eixos, diâmetro equivalente (dependem da escala/recorte)
    grad_    magnitude do gradiente, densidade de bordas (Canny), histograma de
             orientação dos gradientes                                      (gradientes/bordas)
    hog_     HOG do recorte da folha (64x64, células 16x16)                 (gradientes/bordas)

Opções para as ablações das Questões 5 e 6 (cada uma gera outro dataframe):
    --mascaras questao3/mascaras_256_sem_peciolo --saida features_sem_peciolo.csv
    --clahe --saida features_clahe.csv

Além do dataframe, o script faz uma comparação PRELIMINAR de configurações de características
(regressão logística, validação cruzada no TREINO) e gera tabelas e figuras exploratórias.
A avaliação final (vários classificadores, hiperparâmetros, conjunto de teste) é a Questão 5.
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
from PIL import Image
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from skimage.measure import regionprops
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
cv2.setNumThreads(1)

NIVEIS_GLCM = 32
CONFIGURACOES = {   # nome -> prefixos de colunas
    "C1 cor": ["cor_"],
    "C2 textura": ["tex_"],
    "C3 forma (sem tamanho)": ["forma_"],
    "C4 gradientes/bordas (grad_)": ["grad_"],
    "C5 HOG": ["hog_"],
    "C6 cor + textura": ["cor_", "tex_"],
    "C7 cor + textura + forma": ["cor_", "tex_", "forma_"],
    "C8 cor + textura + forma + gradientes": ["cor_", "tex_", "forma_", "grad_"],
    "C9 C8 + tamanho": ["cor_", "tex_", "forma_", "grad_", "tam_"],
    "C10 C8 + HOG": ["cor_", "tex_", "forma_", "grad_", "hog_"],
    "C11 forma + tamanho": ["forma_", "tam_"],
    "C12 tamanho (só)": ["tam_"],
}


# ----------------------------------------------------------------------------
# Leitura
# ----------------------------------------------------------------------------
def carregar_rgb(p) -> np.ndarray:
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"))


def carregar_mascara(p) -> np.ndarray:
    with Image.open(p) as im:
        return (np.asarray(im.convert("L")) > 127).astype(np.uint8)


def achar_pasta(raiz: Path, arg: str, nomes, sub: str):
    if arg:
        return Path(arg)
    for n in nomes:
        c = raiz / n / sub
        if c.is_dir():
            return c
    return None


def clahe_rgb(img: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


# ----------------------------------------------------------------------------
# Características
# ----------------------------------------------------------------------------
def interior(mask: np.ndarray, n: int) -> np.ndarray:
    sel = cv2.erode(mask, np.ones((2 * n + 1, 2 * n + 1), np.uint8)).astype(bool)
    return sel if sel.sum() >= 50 else mask.astype(bool)


def feats_cor(img: np.ndarray, sel: np.ndarray) -> dict:
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    f = {}
    for i, c in enumerate("RGB"):
        f[f"cor_{c}_media"] = float(img[..., i][sel].mean())
        f[f"cor_{c}_desvio"] = float(img[..., i][sel].std())
    for i, c in enumerate(["L", "a", "b"]):
        f[f"cor_{c}_media"] = float(lab[..., i][sel].mean())
        f[f"cor_{c}_desvio"] = float(lab[..., i][sel].std())
    # histogramas normalizados (H: 0-90 em 9 faixas, cobre vermelho-amarelo-verde; S e V: 8 faixas)
    for nome, canal, faixa, nb in (("H", hsv[..., 0], (0, 90), 9), ("S", hsv[..., 1], (0, 256), 8),
                                   ("V", hsv[..., 2], (0, 256), 8)):
        v = np.clip(canal[sel].astype(float), faixa[0], faixa[1] - 1e-6)
        h, _ = np.histogram(v, bins=nb, range=faixa)
        for k, x in enumerate(h / max(1, h.sum())):
            f[f"cor_hist_{nome}_{k}"] = float(x)
    return f


def feats_textura(img: np.ndarray, sel: np.ndarray) -> dict:
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    f = {}
    for P, R in ((8, 1), (16, 2)):
        lbp = local_binary_pattern(g, P, R, method="uniform")
        h, _ = np.histogram(lbp[sel], bins=P + 2, range=(0, P + 2))
        for k, x in enumerate(h / max(1, h.sum())):
            f[f"tex_lbp{P}_{k}"] = float(x)
    # GLCM só com pixels da folha: nível 0 reservado ao "fora da folha" e descartado
    ys, xs = np.nonzero(sel)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    q = np.zeros(g.shape, np.uint8)
    q[sel] = 1 + (g[sel].astype(np.int32) * (NIVEIS_GLCM - 1)) // 256
    q = q[y0:y1, x0:x1]
    ang = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    P = graycomatrix(q, distances=[1, 3], angles=ang, levels=NIVEIS_GLCM, symmetric=True, normed=False)
    P = P.astype(np.float64)
    P[0, :, :, :] = 0
    P[:, 0, :, :] = 0
    P /= np.maximum(P.sum(axis=(0, 1), keepdims=True), 1e-12)
    for prop in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation"):
        v = graycoprops(P, prop).mean(axis=1)      # média sobre as 4 direções (invariância à rotação)
        for d, x in zip((1, 3), v):
            f[f"tex_glcm_{prop}_d{d}"] = float(x)
    return f


def feats_forma(mask: np.ndarray) -> tuple:
    n, _ = cv2.connectedComponents(mask, connectivity=8)
    p = regionprops(mask.astype(np.uint8))[0]
    per = p.perimeter if p.perimeter > 0 else np.nan
    minr, minc, maxr, maxc = p.bbox
    hu = np.sign(p.moments_hu) * np.log10(np.abs(p.moments_hu) + 1e-30)
    maior, menor = p.axis_major_length, p.axis_minor_length
    forma = {
        "forma_extent": float(p.extent), "forma_solidez": float(p.solidity),
        "forma_excentricidade": float(p.eccentricity),
        "forma_circularidade": float(4 * np.pi * p.area / per ** 2) if per == per else np.nan,
        "forma_aspecto_caixa": float((maxr - minr) / max(1, maxc - minc)),
        "forma_alongamento": float(menor / maior) if maior > 0 else np.nan,
        "forma_n_componentes": float(n - 1),
    }
    for k, v in enumerate(hu):
        forma[f"forma_hu{k + 1}"] = float(v)
    tam = {"tam_area_fracao": float(p.area / mask.size), "tam_perimetro": float(per),
           "tam_eixo_maior": float(maior), "tam_eixo_menor": float(menor),
           "tam_diametro_equiv": float(p.equivalent_diameter_area)}
    return forma, tam


def feats_gradiente(img: np.ndarray, sel: np.ndarray) -> dict:
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (0, 0), 1.0).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = np.mod(np.arctan2(gy, gx), np.pi)          # orientação sem sinal, 0..pi
    m, a = mag[sel], ang[sel]
    f = {"grad_mag_media": float(m.mean()), "grad_mag_desvio": float(m.std())}
    g8 = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    for nome, (lo, hi) in (("fraca", (20, 60)), ("forte", (40, 120))):
        e = cv2.Canny(g8, lo, hi) > 0
        f[f"grad_borda_dens_{nome}"] = float(e[sel].mean())
    h, _ = np.histogram(a, bins=12, range=(0, np.pi), weights=m)
    for k, x in enumerate(h / max(h.sum(), 1e-12)):
        f[f"grad_orient_{k}"] = float(x)
    return f


def feats_hog(img: np.ndarray, mask: np.ndarray) -> dict:
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    rec = img[y0:y1, x0:x1].copy()
    rec[mask[y0:y1, x0:x1] == 0] = 255               # fundo branco fora da máscara
    h, w = rec.shape[:2]
    L = max(h, w)
    tela = np.full((L, L, 3), 255, np.uint8)
    tela[(L - h) // 2:(L - h) // 2 + h, (L - w) // 2:(L - w) // 2 + w] = rec
    g = cv2.cvtColor(cv2.resize(tela, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    v = hog(g, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), block_norm="L2-Hys")
    return {f"hog_{k}": float(x) for k, x in enumerate(v)}


def extrair(img: np.ndarray, mask: np.ndarray) -> dict:
    sel = interior(mask, 2)           # exclui a borda (transição folha/fundo) de cor e textura
    sel_g = interior(mask, 4)         # gradientes: exclui o contorno, que domina a magnitude
    forma, tam = feats_forma(mask)
    f = {}
    f.update(feats_cor(img, sel))
    f.update(feats_textura(img, sel))
    f.update(forma)
    f.update(tam)
    f.update(feats_gradiente(img, sel_g))
    f.update(feats_hog(img, mask))
    return f


# ----------------------------------------------------------------------------
# Avaliação preliminar e figuras
# ----------------------------------------------------------------------------
def colunas(df, prefixos):
    return [c for c in df.columns if any(c.startswith(p) for p in prefixos)]


def avaliar_configuracoes(tr: pd.DataFrame, seed: int) -> pd.DataFrame:
    y = tr["classe"].astype(str).values
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    dobras = list(cv.split(np.zeros(len(y)), y, tr["grupo_dup"].values))
    linhas = []
    d = cross_val_score(DummyClassifier(strategy="most_frequent"), np.zeros((len(y), 1)), y, cv=dobras)
    linhas.append({"configuracao": "referência (classe mais frequente)", "n_caracteristicas": 0,
                   "acc_media": d.mean(), "acc_desvio": d.std(), "f1macro_media": np.nan})
    for nome, pref in CONFIGURACOES.items():
        cols = colunas(tr, pref)
        X = np.nan_to_num(tr[cols].values.astype(float))
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1.0))
        acc = cross_val_score(clf, X, y, cv=dobras, scoring="accuracy")
        f1 = cross_val_score(clf, X, y, cv=dobras, scoring="f1_macro")
        linhas.append({"configuracao": nome, "n_caracteristicas": len(cols), "acc_media": acc.mean(),
                       "acc_desvio": acc.std(), "f1macro_media": f1.mean()})
    return pd.DataFrame(linhas)


def df_md(df: pd.DataFrame, casas: int = 3) -> str:
    cab = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "|".join(["---"] * len(df.columns)) + "|"
    linhas = []
    for _, r in df.iterrows():
        cel = [f"{v:.{casas}f}" if isinstance(v, (float, np.floating)) else str(v) for v in r.values]
        linhas.append("| " + " | ".join(cel) + " |")
    return "\n".join([cab, sep] + linhas)


def grupo_de(col: str) -> str:
    return col.split("_")[0]


def fig_configuracoes(tab, out):
    t = tab.iloc[1:].copy()
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(t) + 1.3))
    y = np.arange(len(t))[::-1]
    ax.barh(y, 100 * t["acc_media"], xerr=100 * t["acc_desvio"], color="#4C78A8", capsize=2)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{c} ({n})" for c, n in zip(t.configuracao, t.n_caracteristicas)], fontsize=8)
    for yy, v in zip(y, t["acc_media"]):
        ax.text(100 * v + 0.6, yy, f"{100 * v:.1f}", va="center", fontsize=8)
    ax.axvline(100 * tab.iloc[0].acc_media, color="gray", ls="--", lw=1)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Acurácia (%) — regressão logística, validação cruzada no treino")
    ax.set_title("Comparação preliminar de configurações de características")
    fig.tight_layout()
    fig.savefig(out / "fig_q4_configuracoes.png", dpi=140)
    plt.close(fig)


def fig_ranking(rank, out, n=25):
    t = rank.head(n).iloc[::-1]
    cores = {"cor": "#d62728", "tex": "#2ca02c", "forma": "#1f77b4", "tam": "#7f7f7f", "grad": "#ff7f0e",
             "hog": "#9467bd"}
    fig, ax = plt.subplots(figsize=(8, 0.28 * n + 1.2))
    ax.barh(t["caracteristica"], t["F"], color=[cores[grupo_de(c)] for c in t["caracteristica"]])
    ax.set_xlabel("Estatística F (ANOVA, treino)")
    ax.set_title(f"As {n} características mais discriminativas")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=g) for g, c in cores.items()], fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig_q4_ranking_f.png", dpi=140)
    plt.close(fig)


def fig_distribuicoes(tr, rank, out):
    escolhidas = []
    for g in ("cor", "tex", "forma", "grad", "tam"):
        r = rank[rank.caracteristica.str.startswith(g + "_")]
        if len(r):
            escolhidas.append(r.iloc[0]["caracteristica"])
    for c in rank.caracteristica:
        if len(escolhidas) >= 6:
            break
        if c not in escolhidas and not c.startswith("hog_"):
            escolhidas.append(c)
    cls = sorted(tr["classe"].unique(), key=lambda c: (len(str(c)), str(c)))
    fig, ax = plt.subplots(2, 3, figsize=(15, 7.5))
    for a, c in zip(ax.ravel(), escolhidas):
        a.boxplot([tr[tr.classe == k][c].values for k in cls], tick_labels=cls)
        a.set_title(c, fontsize=10)
        a.set_xlabel("Classe")
    fig.suptitle("Melhor característica de cada grupo, por classe (treino)")
    fig.tight_layout()
    fig.savefig(out / "fig_q4_distribuicoes.png", dpi=130)
    plt.close(fig)


def fig_correlacao(tr, cols, out):
    X = tr[cols].astype(float)
    corr = X.corr().abs().fillna(0)
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(corr.values, cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, label="|correlação|")
    grupos = [grupo_de(c) for c in cols]
    lim = [i for i in range(1, len(cols)) if grupos[i] != grupos[i - 1]]
    for i in lim:
        ax.axhline(i - 0.5, color="w", lw=0.8)
        ax.axvline(i - 0.5, color="w", lw=0.8)
    centros = [(a + b) / 2 for a, b in zip([0] + lim, lim + [len(cols)])]
    ax.set_xticks(centros)
    ax.set_xticklabels(sorted(set(grupos), key=grupos.index))
    ax.set_yticks(centros)
    ax.set_yticklabels(sorted(set(grupos), key=grupos.index))
    ax.set_title("Correlação absoluta entre características (sem HOG)")
    fig.tight_layout()
    fig.savefig(out / "fig_q4_correlacao.png", dpi=140)
    plt.close(fig)
    return corr


def fig_pca(tr, cols, out):
    X = np.nan_to_num(tr[cols].values.astype(float))
    Z = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2, random_state=0).fit(Z)
    P = pca.transform(Z)
    cls = sorted(tr["classe"].unique(), key=lambda c: (len(str(c)), str(c)))
    cmap = plt.get_cmap("tab20")
    fig, ax = plt.subplots(figsize=(8, 6.5))
    for i, c in enumerate(cls):
        m = (tr["classe"] == c).values
        ax.scatter(P[m, 0], P[m, 1], s=12, alpha=0.7, color=cmap(i % 20), label=c)
    ax.set_xlabel(f"PC1 ({100 * pca.explained_variance_ratio_[0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({100 * pca.explained_variance_ratio_[1]:.1f}%)")
    ax.set_title("PCA das características (padronizadas, treino, sem HOG)")
    ax.legend(ncol=3, fontsize=7, title="Classe")
    fig.tight_layout()
    fig.savefig(out / "fig_q4_pca.png", dpi=140)
    plt.close(fig)
    return pca.explained_variance_ratio_[:2].sum()


# ----------------------------------------------------------------------------
# Principal
# ----------------------------------------------------------------------------
def main():
    raiz = Path(__file__).resolve().parent.parent
    base = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="AV2 PDI - Q4: extração de características")
    ap.add_argument("--cache", default="")
    ap.add_argument("--mascaras", default="")
    ap.add_argument("--split", default=str(raiz / "questao1" / "resultados" / "split_treino_teste.csv"))
    ap.add_argument("--out", default=str(base / "resultados"))
    ap.add_argument("--saida", default="features.csv", help="nome do dataframe gerado")
    ap.add_argument("--clahe", action="store_true", help="aplica CLAHE antes de extrair (ablação da Questão 2)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sem-analise", action="store_true", help="só gera o dataframe (útil nas ablações)")
    args = ap.parse_args()

    cache = achar_pasta(raiz, args.cache, ("questao2", "questão2"), "cache_256")
    masc = achar_pasta(raiz, args.mascaras, ("questao3", "questão3"), "mascaras_256")
    if cache is None or not cache.is_dir():
        sys.exit("cache_256 (Questão 2) não encontrado. Use --cache <pasta>.")
    if masc is None or not masc.is_dir():
        sys.exit("mascaras_256 (Questão 3) não encontrado. Use --mascaras <pasta>.")
    if not Path(args.split).is_file():
        sys.exit(f"Divisão da Questão 1 não encontrada: {args.split}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    split = pd.read_csv(args.split, dtype={"classe": str})
    imgs = {p.stem: p for p in cache.rglob("*.png")}
    mks = {p.stem: p for p in masc.rglob("*.png")}
    falt = [i for i in split.id_imagem if i not in imgs or i not in mks]
    if falt:
        sys.exit(f"{len(falt)} imagens sem imagem/máscara correspondente (ex.: {falt[:3]})")

    print(f"[1/3] Extraindo características de {len(split)} imagens"
          f"{' (com CLAHE)' if args.clahe else ''}\n      imagens: {cache}\n      máscaras: {masc}")
    t0 = time.time()
    linhas, vazias = [], 0
    for k, r in enumerate(split.itertuples(), 1):
        img = carregar_rgb(imgs[r.id_imagem])
        mask = carregar_mascara(mks[r.id_imagem])
        if mask.sum() < 50:
            vazias += 1
            continue
        if args.clahe:
            img = clahe_rgb(img)
        f = {"id_imagem": r.id_imagem, "classe": r.classe, "conjunto": r.conjunto}
        f.update(extrair(img, mask))
        linhas.append(f)
        if k % 50 == 0 or k == len(split):
            print(f"      {k}/{len(split)}  ({time.time() - t0:.0f}s)", end="\r", flush=True)
    print()
    df = pd.DataFrame(linhas)
    n_nan = int(df.drop(columns=["id_imagem", "classe", "conjunto"]).isna().sum().sum())
    df.to_csv(out / args.saida, index=False)
    print(f"      dataframe: {df.shape[0]} linhas x {df.shape[1]} colunas -> {out / args.saida}"
          f"  (máscaras vazias: {vazias}, valores NaN: {n_nan})")
    if args.sem_analise:
        return

    print("[2/3] Análise exploratória e comparação preliminar de configurações...")
    df = df.merge(split[["id_imagem", "grupo_dup"]], on="id_imagem")
    tr = df[df.conjunto == "treino"].reset_index(drop=True)
    feat_cols = [c for c in df.columns if c not in ("id_imagem", "classe", "conjunto", "grupo_dup")]
    contagem = pd.Series([grupo_de(c) for c in feat_cols]).value_counts()
    tabela_grupos = pd.DataFrame({"grupo": contagem.index, "n_colunas": contagem.values})

    X = np.nan_to_num(tr[feat_cols].values.astype(float))
    F, pv = f_classif(X, tr["classe"].values)
    rank = pd.DataFrame({"caracteristica": feat_cols, "F": np.nan_to_num(F), "p": pv}) \
        .sort_values("F", ascending=False).reset_index(drop=True)
    rank["grupo"] = rank.caracteristica.map(grupo_de)
    rank.to_csv(out / "q4_ranking_f.csv", index=False)
    f_grupo = rank.groupby("grupo")["F"].agg(["mean", "max", "count"]).reset_index() \
        .rename(columns={"mean": "F_medio", "max": "F_max", "count": "n"})
    f_grupo.to_csv(out / "q4_f_por_grupo.csv", index=False)

    tab_cfg = avaliar_configuracoes(tr, args.seed)
    tab_cfg.to_csv(out / "q4_configuracoes.csv", index=False)
    (out / "configuracoes_caracteristicas.json").write_text(
        json.dumps(CONFIGURACOES, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[3/3] Figuras e relatório...")
    sem_hog = [c for c in feat_cols if not c.startswith("hog_")]
    fig_configuracoes(tab_cfg, out)
    fig_ranking(rank, out)
    fig_distribuicoes(tr, rank, out)
    corr = fig_correlacao(tr, sem_hog, out)
    var2 = fig_pca(tr, [c for c in sem_hog if not c.startswith("tam_")], out)
    triu = np.triu(np.ones(corr.shape, bool), 1)
    n_pares_alta = int((corr.values[triu] > 0.95).sum())
    var_zero = [c for c in feat_cols if tr[c].std() < 1e-9]

    resumo = {
        "dataframe": str(out / args.saida), "linhas": int(df.shape[0]), "colunas_caracteristicas": len(feat_cols),
        "colunas_por_grupo": {k: int(v) for k, v in contagem.items()}, "valores_nan": n_nan,
        "mascaras_vazias": vazias, "clahe": bool(args.clahe), "mascaras": str(masc),
        "pares_correlacao_acima_0.95_sem_hog": n_pares_alta, "colunas_variancia_zero": var_zero,
        "pca_2_componentes_variancia_%": float(100 * var2),
        "top10_F": rank.head(10)[["caracteristica", "F"]].round(1).to_dict(orient="records"),
        "acuracia_preliminar_%": {c: round(100 * a, 2) for c, a in zip(tab_cfg.configuracao, tab_cfg.acc_media)},
    }
    (out / "resumo_q4.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")

    tc = tab_cfg.copy()
    tc["acurácia (%)"] = [f"{100 * m:.1f} ± {100 * s:.1f}" for m, s in zip(tc.acc_media, tc.acc_desvio)]
    tc["F1 macro (%)"] = [f"{100 * f:.1f}" if f == f else "-" for f in tc.f1macro_media]
    md = f"""# Questão 4 — Extração de características (texto-base gerado automaticamente)

> Revise, interprete as figuras e complete as conclusões.

## 4.1 Dataframe
{df.shape[0]} linhas (uma por imagem) e {len(feat_cols)} colunas de características, mais `id_imagem`, `classe` e `conjunto`.
Máscaras vazias: {vazias}; valores NaN: {n_nan}; colunas de variância zero no treino: {len(var_zero)}.

{df_md(tabela_grupos)}

## 4.2 Poder discriminativo (ANOVA, treino)
{df_md(f_grupo, 1)}

Top 10: {', '.join(f"`{r['caracteristica']}` (F={r['F']:.0f})" for r in resumo['top10_F'])}.
Figuras: `fig_q4_ranking_f.png`, `fig_q4_distribuicoes.png`.

## 4.3 Redundância e estrutura
Pares de características (sem HOG) com |correlação| > 0,95: {n_pares_alta}. PCA (2 componentes, sem HOG e sem `tam_`): {100 * var2:.1f}% da variância.
Figuras: `fig_q4_correlacao.png`, `fig_q4_pca.png`.

## 4.4 Comparação preliminar de configurações (regressão logística, validação cruzada no treino)
{df_md(tc[['configuracao', 'n_caracteristicas', 'acurácia (%)', 'F1 macro (%)']])}

Figura: `fig_q4_configuracoes.png`. A avaliação final está na Questão 5.
"""
    (out / "relatorio_q4_trechos.md").write_text(md, encoding="utf-8")
    print(f"\nConcluído em {time.time() - t0:.0f}s. Resultados em: {out.resolve()}")


if __name__ == "__main__":
    main()

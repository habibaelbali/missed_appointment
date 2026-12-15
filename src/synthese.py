"""Ma page de synthèse (version courte et visuelle) sur les rendez-vous manqués.

Ce script lit le CSV Kaggle, refait le même nettoyage que dans mon notebook,
puis écrit la page docs/synthese.html.
Pour le lancer, depuis le dossier du projet :  python src/synthese.py
"""
from pathlib import Path
import html
import pandas as pd
from datetime import date

CSV = Path("data/missed_appointment.csv")
SORTIE = Path("docs/index.html")

# Les 3 résultats de mon notebook : je les compare à ceux du script pour vérifier que je retrouve les mêmes
ATTENDU = {"rdv": 110521, "absents": 22314, "taux": 20.2}

# ---------- 1. Je charge les données et je les nettoie (comme dans mon notebook) ----------
df = pd.read_csv(CSV)
df = df.rename(columns={
    "ScheduledDay": "date_rdv_pris", "AppointmentDay": "date_rdv",
    "Scholarship": "aide", "SMS_received": "sms", "No-show": "no_show",
})
df["absent"] = (df["no_show"] == "Yes").astype(int)        # j'ai supposé que "Yes" veut dire absent
df["date_rdv_pris"] = pd.to_datetime(df["date_rdv_pris"].astype(str).str[:10])
df["date_rdv"] = pd.to_datetime(df["date_rdv"].astype(str).str[:10])
df["delay_days"] = (df["date_rdv"] - df["date_rdv_pris"]).dt.days
n_avant = len(df)
df = df[(df["delay_days"] >= 0) & (df["Age"] >= 0)].copy()  # je retire les lignes impossibles (âge ou délai négatif)
print(f"Lignes retirées : {n_avant - len(df)} (le notebook en retire 6)")

df["tranche_age"] = pd.cut(df["Age"], [-1, 17, 34, 49, 64, 200],
    labels=["Moins de 18", "18-34", "35-49", "50-64", "65 et +"])
df["tranche_delai"] = pd.cut(df["delay_days"], [-1, 0, 7, 30, 10**6],
    labels=["Même jour", "1-7 jours", "8-30 jours", "Plus de 30 jours"])

# ---------- 2. Je calcule les taux d'absence ----------
def taux(groupes):
    # taux d'absence (en %) et nombre de rendez-vous pour chaque groupe
    t = df.groupby(groupes, observed=True)["absent"].agg(["count", "mean"])
    t["mean"] = (t["mean"] * 100).round(1)
    return t

glob = {"rdv": len(df), "absents": int(df["absent"].sum()),
        "taux": round(df["absent"].mean() * 100, 1)}
for k, v in ATTENDU.items():
    print(f"{k}: {glob[k]} (notebook : {v}) ->", "OK" if glob[k] == v else "ÉCART")

par_age, par_delai = taux("tranche_age"), taux("tranche_delai")
par_sms_delai = taux(["tranche_delai", "sms"])
# tableau âge x délai : taux d'absence dans chaque case
grille = df.pivot_table(index="tranche_age", columns="tranche_delai",
                        values="absent", aggfunc="mean", observed=True) * 100


# ---------- 3. La régression logistique de la section 8 de mon notebook, refaite ici ----------
# Je recalcule le même modèle (absent en fonction du délai, de l'âge, du SMS, etc.) pour que
# les pages affichent toujours les mêmes chiffres que mon notebook. Ici j'utilise numpy
# (méthode de Newton) pour que le script n'ait pas besoin de statsmodels.
import math
import numpy as np

JOURS_MODELE = ["Tuesday", "Wednesday", "Thursday", "Friday"]    # le lundi sert de référence
GROUPES_DELAI = ["Même jour", "1-7 jours", "8-30 jours", "Plus de 30 jours"]

# Résultats de mon notebook (statsmodels) : sert de contrôle, et de secours si le calcul échoue.
# Pour chaque variable : (odds ratio, borne basse, borne haute) de l'intervalle à 95 %.
NOTEBOOK = {
    "n": 110482, "auc": 0.72, "auc_test": 0.719,
    "delai": [4.2, 25.1, 32.8, 34.8], "sms_sans": 34.8, "sms_avec": 30.2,
    # effets en points d'absence (écarts entre les taux prédits de mon notebook, section 8)
    "effets": {"delai 1-7 jours": 20.9, "delai 8-30 jours": 28.6, "delai Plus de 30 jours": 30.6, "sms": -4.6},
    "or": {
        "delai 1-7 jours": (7.669, 7.254, 8.108), "delai 8-30 jours": (11.264, 10.636, 11.929),
        "delai Plus de 30 jours": (12.341, 11.545, 13.192), "homme": (1.016, 0.983, 1.051),
        "jour Friday": (0.974, 0.926, 1.024), "jour Thursday": (0.885, 0.840, 0.932),
        "jour Tuesday": (0.998, 0.952, 1.046), "jour Wednesday": (0.929, 0.886, 0.973),
        "age_10ans": (0.911, 0.903, 0.918), "sms": (0.808, 0.780, 0.836),
        "aide": (1.299, 1.235, 1.366), "hypertension": (0.932, 0.887, 0.980),
        "diabete": (1.122, 1.047, 1.202), "alcool": (1.396, 1.272, 1.532),
        "handicap": (1.134, 1.011, 1.273),
    },
}

def sigmoide(z):
    return 1 / (1 + np.exp(-z))

def ajuster_logit(X, y):
    """Régression logistique : je cherche les coefficients par itérations (méthode de Newton)."""
    beta = np.zeros(X.shape[1])
    for _ in range(100):
        p = sigmoide(X @ beta)
        H = X.T @ (X * (p * (1 - p))[:, None])       # courbure de la vraisemblance
        pas = np.linalg.solve(H, X.T @ (y - p))
        beta = beta + pas
        if np.abs(pas).max() < 1e-10:
            break
    p = sigmoide(X @ beta)
    H = X.T @ (X * (p * (1 - p))[:, None])
    return beta, np.linalg.inv(H)                    # coefficients et leur matrice de covariance

def auc(y, p):
    """Probabilité qu'un rendez-vous manqué ait une proba prédite plus haute qu'un rendez-vous honoré."""
    rangs = pd.Series(p).rank().values
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    return (rangs[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def matrice(d):
    """Une colonne par variable du modèle (références : même jour, femme, lundi)."""
    X = pd.DataFrame(index=d.index)
    X["Intercept"] = 1.0
    for g in GROUPES_DELAI[1:]:
        X["delai " + g] = (d["tranche_delai"] == g).astype(float)
    X["age_10ans"] = d["Age"] / 10
    X["sms"] = d["sms"].astype(float)
    X["aide"] = d["aide"].astype(float)
    X["hypertension"] = d["Hipertension"].astype(float)
    X["diabete"] = d["Diabetes"].astype(float)
    X["alcool"] = d["Alcoholism"].astype(float)
    X["handicap"] = (d["Handcap"] > 0).astype(float)
    X["homme"] = (d["Gender"] == "M").astype(float)
    for j in JOURS_MODELE:
        X["jour " + j] = (d["jour"] == j).astype(float)
    return X

def calculer_modele():
    manquantes = [c for c in ["Gender", "Hipertension", "Diabetes", "Alcoholism", "Handcap"] if c not in df.columns]
    if manquantes:
        print("Modèle : colonnes absentes du CSV :", manquantes)
        return None
    d = df.copy()
    d["jour"] = d["date_rdv"].dt.day_name()
    d = d[d["jour"] != "Saturday"]                    # comme dans le notebook : samedi exclu
    X = matrice(d)
    y = d["absent"].values.astype(float)
    beta, cov = ajuster_logit(X.values, y)
    se = np.sqrt(np.diag(cov))
    tableau = {}
    for i, nom in enumerate(X.columns):
        if nom == "Intercept":
            continue
        z = beta[i] / se[i]
        tableau[nom] = (math.exp(beta[i]), math.exp(beta[i] - 1.96 * se[i]),
                        math.exp(beta[i] + 1.96 * se[i]), math.erfc(abs(z) / math.sqrt(2)))
    proba = sigmoide(X.values @ beta)
    # même vérification que dans le notebook : j'ajuste sur 70 % et je juge sur les 30 % restants
    train = d.sample(frac=0.7, random_state=42)
    test = d.drop(train.index)
    b_tr, _ = ajuster_logit(X.loc[train.index].values, train["absent"].values.astype(float))
    p_te = sigmoide(X.loc[test.index].values @ b_tr)
    # taux d'absence prédit selon le délai, pour le même profil moyen
    delai = []
    for g in GROUPES_DELAI:
        Xg = X.copy()
        for g2 in GROUPES_DELAI[1:]:
            Xg["delai " + g2] = 1.0 if g2 == g else 0.0
        delai.append(float(sigmoide(Xg.values @ beta).mean() * 100))
    # effet du SMS, seulement sur les rendez-vous pris à plus de 7 jours
    loin = X[(d["delay_days"] > 7).values]
    sms = {}
    for s in (0, 1):
        Xs = loin.copy()
        Xs["sms"] = float(s)
        sms[s] = float(sigmoide(Xs.values @ beta).mean() * 100)
    # effet de chaque variable en points d'absence : je change la variable pour tous les rendez-vous
    # (avec / sans) et je compare le taux d'absence prédit moyen
    def moyenne(Xm):
        return float(sigmoide(Xm.values @ beta).mean() * 100)
    effets = {}
    for cle in ["aide", "hypertension", "diabete", "alcool", "handicap", "homme"]:
        X0, X1 = X.copy(), X.copy()
        X0[cle], X1[cle] = 0.0, 1.0
        effets[cle] = moyenne(X1) - moyenne(X0)
    Xage = X.copy()
    Xage["age_10ans"] = Xage["age_10ans"] + 1                     # 10 ans de plus pour tout le monde
    effets["age_10ans"] = moyenne(Xage) - moyenne(X)
    for j in JOURS_MODELE:                                        # chaque jour comparé au lundi
        X0, X1 = X.copy(), X.copy()
        for j2 in JOURS_MODELE:
            X0["jour " + j2], X1["jour " + j2] = 0.0, 1.0 if j2 == j else 0.0
        effets["jour " + j] = moyenne(X1) - moyenne(X0)
    effets["sms"] = sms[1] - sms[0]                               # rendez-vous à plus de 7 jours
    for i, g in enumerate(GROUPES_DELAI[1:], start=1):
        effets["delai " + g] = delai[i] - delai[0]
    return {"n": len(d), "auc": float(auc(y, proba)), "effets": effets,
            "auc_test": float(auc(test["absent"].values.astype(float), p_te)),
            "or": tableau, "delai": delai, "sms_sans": sms[0], "sms_avec": sms[1]}

try:
    MOD = calculer_modele()
except Exception as e:                                # si le calcul échoue, je garde les chiffres du notebook
    print("Modèle : calcul impossible :", e)
    MOD = None

if MOD is None:
    SOURCE_MODELE = "notebook"
    MOD = {**NOTEBOOK, "or": {k: (v[0], v[1], v[2], None) for k, v in NOTEBOOK["or"].items()}}
    print("Modèle : j'utilise les chiffres de mon notebook (calcul non fait).")
else:
    SOURCE_MODELE = "calcul"
    def verifier(nom, calcule, attendu, decimales):
        ok = abs(calcule - attendu) <= 1.5 * 10 ** -decimales
        print(f"modèle {nom}: {calcule:.{decimales}f} (notebook : {attendu}) ->", "OK" if ok else "ÉCART")
    verifier("lignes", MOD["n"], NOTEBOOK["n"], 0)
    verifier("AUC", MOD["auc"], NOTEBOOK["auc"], 2)
    verifier("AUC test", MOD["auc_test"], NOTEBOOK["auc_test"], 3)
    for i, g in enumerate(GROUPES_DELAI):
        verifier("taux prédit " + g, MOD["delai"][i], NOTEBOOK["delai"][i], 1)
    verifier("SMS = 0", MOD["sms_sans"], NOTEBOOK["sms_sans"], 1)
    verifier("SMS = 1", MOD["sms_avec"], NOTEBOOK["sms_avec"], 1)
    for nom in ["delai 1-7 jours", "delai 8-30 jours", "delai Plus de 30 jours", "sms", "age_10ans"]:
        verifier("odds ratio " + nom, MOD["or"][nom][0], NOTEBOOK["or"][nom][0], 3)
    print("effets en points d'absence (à comparer avec la cellule 8.6 du notebook) :",
          {k: round(v, 1) for k, v in MOD["effets"].items()})

# ---------- 4. Ma page de synthèse : une histoire en quelques blocs, pour quelqu'un qui n'est pas du domaine ----------
SORTIE = Path("docs/synthese.html")

def fr(x, d=1):
    """Nombre à la française : virgule décimale."""
    return f"{x:.{d}f}".replace(".", ",")

def milliers(n):
    return f"{int(n):,}".replace(",", " ")

n_rdv = len(df)
n_abs = int(df["absent"].sum())
t_glob = float(df["absent"].mean() * 100)
sur = max(2, round(100 / t_glob))
periode = f'{df["date_rdv"].min():%d/%m/%Y} au {df["date_rdv"].max():%d/%m/%Y}'
delai_moyen = float(df["delay_days"].mean())
M = MOD

d_ = par_delai["mean"]
a_ = par_age["mean"]
tmax = float(max(d_.max(), a_.max()))


def barres(serie, effectifs, plus_haut):
    """Une ligne par groupe : nom, barre, taux. La barre la plus haute est en corail."""
    lignes = []
    for nom, val in serie.items():
        couleur = "corail" if nom == plus_haut else "marine"
        lignes.append(
            '<div class="ligne"><div class="nom">' + html.escape(str(nom)) +
            '<small>' + milliers(effectifs.loc[nom, "count"]) + ' rendez-vous</small></div>'
            '<div class="piste"><div class="barre ' + couleur + '" style="width:' + f"{max(val / tmax * 100, 2):.1f}" + '%"></div></div>'
            '<div class="val">' + fr(val) + ' %</div></div>')
    return "\n".join(lignes)


# --- Bloc 1 : le délai d'attente
if d_.iloc[-1] >= 1.5 * d_.iloc[0]:
    titre_delai = "Plus le rendez-vous est lointain, plus on s'absente"
    texte_delai = ("Le jour même, " + fr(d_.iloc[0]) + " % des rendez-vous sont manqués. "
                   "Au-delà d'un mois, " + fr(d_.iloc[-1]) + " %.")
else:
    titre_delai = "Le délai d'attente change peu les absences"
    texte_delai = "Le taux va de " + fr(d_.min()) + " % à " + fr(d_.max()) + " % selon le délai."
barres_delai = barres(d_, par_delai, d_.idxmax())

# --- Bloc 2 : l'âge
NOMS_AGE = {"Moins de 18": "les moins de 18 ans", "18-34": "les 18-34 ans", "35-49": "les 35-49 ans",
            "50-64": "les 50-64 ans", "65 et +": "les 65 ans et plus"}
haut, bas = a_.idxmax(), a_.idxmin()
nom_haut, nom_bas = NOMS_AGE.get(str(haut), str(haut)), NOMS_AGE.get(str(bas), str(bas))
titre_age = nom_haut[0].upper() + nom_haut[1:] + " s'absentent le plus"
col_loin = grille[GROUPES_DELAI[-1]].dropna()
ecart_loin = float(col_loin.max() - col_loin.min())
texte_age = (fr(a_.max()) + " % chez " + nom_haut + ", " + fr(a_.min()) + " % chez " + nom_bas +
             ". L'écart reste visible à délai égal : jusqu'à " + fr(ecart_loin) + " points pour les rendez-vous pris plus d'un mois à l'avance.")
barres_age = barres(a_, par_age, haut)

# --- Bloc 3 : le piège du SMS
sms_brut = df.groupby("sms")["absent"].mean() * 100
sms_d = par_sms_delai["mean"].unstack("sms")
eff_sms = par_sms_delai["count"].unstack("sms")
groupe_sms = None
for g in ["8-30 jours", "Plus de 30 jours", "1-7 jours"]:
    if g in sms_d.index and 0 in sms_d.columns and 1 in sms_d.columns:
        if eff_sms.loc[g, 0] >= 30 and eff_sms.loc[g, 1] >= 30:
            groupe_sms = g
            break


def paire(val_a, val_b):
    mx = max(val_a, val_b, 1)
    return ('<div class="ligne p"><div class="nom">Sans SMS</div><div class="piste"><div class="barre gris" style="width:' + f"{val_a / mx * 100:.1f}" + '%"></div></div><div class="val">' + fr(val_a) + ' %</div></div>'
            '<div class="ligne p"><div class="nom">Avec SMS</div><div class="piste"><div class="barre teal" style="width:' + f"{val_b / mx * 100:.1f}" + '%"></div></div><div class="val">' + fr(val_b) + ' %</div></div>')


sms_premier = paire(float(sms_brut.get(0, 0)), float(sms_brut.get(1, 0)))
if groupe_sms:
    sms_egal = paire(float(sms_d.loc[groupe_sms, 0]), float(sms_d.loc[groupe_sms, 1]))
    titre_egal = "À délai égal (" + groupe_sms.lower() + ")"
else:
    sms_egal, titre_egal = "<p class='petit'>Pas assez de rendez-vous pour comparer.</p>", "À délai égal"

part_loin = float((df["delay_days"] > 7).mean() * 100)


# --- Vrais graphiques en SVG (pas de JavaScript) ---
def svg_courbe():
    """Taux d'absence selon le délai, découpé plus finement (courbe + aire)."""
    bornes = [-1, 0, 3, 7, 14, 30, 60, 10**6]
    noms = ["Jour même", "1-3", "4-7", "8-14", "15-30", "31-60", "60 j +"]
    tr = pd.cut(df["delay_days"], bornes, labels=noms)
    g = df.groupby(tr, observed=True)["absent"].agg(["count", "mean"])
    g = g[g["count"] >= 30]
    W, H, ml, mr, mt, mb = 520, 340, 42, 16, 30, 46
    mx = max(10.0, float(g["mean"].max() * 100) * 1.2)
    mx = (int(mx / 10) + 1) * 10
    n = len(g)
    px = lambda i: ml + (W - ml - mr) * (i + 0.5) / n
    py = lambda v: H - mb - v / mx * (H - mt - mb)
    o = ['<svg viewBox="0 0 %d %d" role="img" aria-label="Taux d\'absence selon le délai">' % (W, H)]
    for t in range(0, int(mx) + 1, 10):
        o.append('<line x1="%d" x2="%d" y1="%.1f" y2="%.1f" stroke="#E3E7EC"/><text x="%d" y="%.1f" text-anchor="end" class="ax">%d %%</text>' % (ml, W - mr, py(t), py(t), ml - 6, py(t) + 4, t))
    pts = [(px(i), py(float(v) * 100)) for i, v in enumerate(g["mean"])]
    aire = " ".join("%.1f,%.1f" % q for q in [(pts[0][0], py(0))] + pts + [(pts[-1][0], py(0))])
    o.append('<polygon points="%s" fill="#1D6E91" opacity=".13"/>' % aire)
    o.append('<polyline points="%s" fill="none" stroke="#1D6E91" stroke-width="3.5" stroke-linejoin="round" stroke-linecap="round"/>' % " ".join("%.1f,%.1f" % q for q in pts))
    for i, ((x, y), v) in enumerate(zip(pts, g["mean"])):
        o.append('<circle cx="%.1f" cy="%.1f" r="6" fill="#fff" stroke="#1D6E91" stroke-width="3"/>' % (x, y))
        o.append('<text x="%.1f" y="%.1f" text-anchor="middle" class="vl">%s %%</text>' % (x, y - 12, fr(float(v) * 100)))
        o.append('<text x="%.1f" y="%d" text-anchor="middle" class="ax">%s</text>' % (x, H - mb + 18, g.index[i]))
    o.append('</svg>')
    return "".join(o)


def svg_carte():
    """Carte de chaleur : taux d'absence par âge et par délai."""
    ages = list(grille.index)
    delais = [d for d in GROUPES_DELAI if d in grille.columns]
    eff = df.pivot_table(index="tranche_age", columns="tranche_delai", values="absent", aggfunc="count", observed=True)
    vals = grille.values[~pd.isna(grille.values)]
    mx = float(vals.max()) if len(vals) else 1.0
    W, ml, mt, ch = 520, 104, 34, 60
    cw = (W - ml - 6) / len(delais)
    H = mt + ch * len(ages) + 8
    o = ['<svg viewBox="0 0 %d %d" role="img" aria-label="Taux d\'absence par âge et par délai">' % (W, H)]
    for j, d in enumerate(delais):
        o.append('<text x="%.1f" y="22" text-anchor="middle" class="ax">%s</text>' % (ml + cw * (j + .5), d))
    for i, a in enumerate(ages):
        o.append('<text x="%d" y="%.1f" text-anchor="end" class="ax">%s</text>' % (ml - 8, mt + ch * i + ch / 2 + 4, a))
        for j, d in enumerate(delais):
            v = grille.loc[a, d]
            n = eff.loc[a, d] if (a in eff.index and d in eff.columns) else 0
            x, y = ml + cw * j + 2, mt + ch * i + 2
            if pd.isna(v) or n < 30:
                o.append('<rect x="%.1f" y="%d" width="%.1f" height="%d" rx="6" fill="#EEF1F5"/><text x="%.1f" y="%.1f" text-anchor="middle" class="ax">–</text>' % (x, y, cw - 4, ch - 4, x + (cw - 4) / 2, y + ch / 2 + 2))
                continue
            k = max(0.0, min(1.0, float(v) / mx))
            # du bleu très clair au bleu foncé
            r, g_, b = int(227 - 212 * k), int(240 - 164 * k), int(247 - 142 * k)
            clair = k < .5
            o.append('<rect x="%.1f" y="%d" width="%.1f" height="%d" rx="6" fill="rgb(%d,%d,%d)"/><text x="%.1f" y="%.1f" text-anchor="middle" class="cv" fill="%s">%s</text>' % (x, y, cw - 4, ch - 4, r, g_, b, x + (cw - 4) / 2, y + ch / 2 + 2, "#0F2A4A" if clair else "#fff", fr(float(v))))
    o.append('</svg>')
    return "".join(o)


def svg_ecarts():
    """Pour chaque délai : taux sans SMS (gris) et avec SMS (vert), reliés par un trait."""
    lignes = [g for g in ["1-7 jours", "8-30 jours", "Plus de 30 jours"]
              if g in sms_d.index and 0 in sms_d.columns and 1 in sms_d.columns
              and eff_sms.loc[g, 0] >= 30 and eff_sms.loc[g, 1] >= 30]
    if not lignes:
        return "<p class='petit'>Pas assez de rendez-vous pour comparer.</p>"
    W, ml, mr, rh, mt = 520, 132, 20, 72, 30
    vs = [float(sms_d.loc[g, k]) for g in lignes for k in (0, 1)]
    lo, hi = max(0, min(vs) - 6), max(vs) + 6
    px = lambda v: ml + (W - ml - mr) * (v - lo) / (hi - lo)
    H = mt + rh * len(lignes) + 30
    o = ['<svg viewBox="0 0 %d %d" role="img" aria-label="Taux d\'absence avec et sans SMS, à délai égal">' % (W, H)]
    o.append('<circle cx="%d" cy="12" r="6" fill="#9AA6B5"/><text x="%d" y="16" class="ax">Sans SMS</text><circle cx="%d" cy="12" r="6" fill="#2BA9A0"/><text x="%d" y="16" class="ax">Avec SMS</text>' % (ml, ml + 12, ml + 110, ml + 122))
    for i, g in enumerate(lignes):
        y = mt + rh * i + rh / 2
        a, b = float(sms_d.loc[g, 0]), float(sms_d.loc[g, 1])
        o.append('<text x="%d" y="%.1f" text-anchor="end" class="ax">%s</text>' % (ml - 14, y + 4, g))
        o.append('<line x1="%d" x2="%d" y1="%.1f" y2="%.1f" stroke="#E3E7EC"/>' % (ml, W - mr, y, y))
        o.append('<line x1="%.1f" x2="%.1f" y1="%.1f" y2="%.1f" stroke="#0F2A4A" stroke-width="3" opacity=".35" stroke-linecap="round"/>' % (px(a), px(b), y, y))
        o.append('<circle cx="%.1f" cy="%.1f" r="9" fill="#9AA6B5"/><circle cx="%.1f" cy="%.1f" r="9" fill="#2BA9A0"/>' % (px(a), y, px(b), y))
        proche = abs(px(a) - px(b)) < 46  # valeurs très proches : on écarte les étiquettes
        for v, c in ((a, "#5B6676"), (b, "#0B7A70")):
            if proche:
                gauche = v <= min(a, b)
                o.append('<text x="%.1f" y="%.1f" text-anchor="%s" class="vl" fill="%s">%s</text>' % (px(v) + (-12 if gauche else 12), y - 15, "end" if gauche else "start", c, fr(v)))
            else:
                o.append('<text x="%.1f" y="%.1f" text-anchor="middle" class="vl" fill="%s">%s</text>' % (px(v), y - 15, c, fr(v)))
    o.append('</svg>')
    return "".join(o)


def svg_anneau():
    """Anneau : part des rendez-vous manqués."""
    c = 2 * math.pi * 78
    part = t_glob / 100 * c
    return ('<svg viewBox="0 0 220 220" role="img" aria-label="Part des rendez-vous manqués">'
            '<circle cx="110" cy="110" r="78" fill="none" stroke="rgba(255,255,255,.18)" stroke-width="30"/>'
            '<circle cx="110" cy="110" r="78" fill="none" stroke="#1D6E91" stroke-width="30" stroke-linecap="butt" '
            'stroke-dasharray="%.1f %.1f" transform="rotate(-90 110 110)"/>'
            '<text x="110" y="112" text-anchor="middle" fill="#fff" style="font-size:44px;font-weight:800">%s %%</text>'
            '<text x="110" y="136" text-anchor="middle" fill="#fff" opacity=".75" style="font-size:14px">manqués</text></svg>') % (part, c - part, fr(t_glob, 0))


# phrase sur le SMS : écrite d'après les chiffres
_g = [g for g in ["1-7 jours", "8-30 jours", "Plus de 30 jours"] if g in sms_d.index and 0 in sms_d.columns and 1 in sms_d.columns
      and eff_sms.loc[g, 0] >= 30 and eff_sms.loc[g, 1] >= 30]
_moins = [g for g in _g if sms_d.loc[g, 1] < sms_d.loc[g, 0]]
if _g and len(_moins) == len(_g):
    phrase_egal = "À délai égal, c'est l'inverse : les rendez-vous avec SMS sont moins souvent manqués."
elif _moins:
    phrase_egal = "À délai égal, l'écart dépend du délai : moins d'absences avec SMS pour " + ", ".join(g.lower() for g in _moins) + "."
else:
    phrase_egal = "À délai égal, je ne vois pas moins d'absences avec SMS."

# conclusion : écrite d'après les chiffres
_p = ["Le <strong>délai d'attente</strong> est le facteur le plus lié aux absences (" + fr(d_.iloc[0]) + " % le jour même, " + fr(d_.iloc[-1]) + " % au-delà d'un mois)."]
_p.append("L'âge joue aussi : " + nom_haut + " s'absentent le plus.")
_p.append("Le SMS est une <strong>piste à tester</strong>, pas une preuve.")
conclusion = " ".join(_p) if d_.iloc[-1] >= 1.5 * d_.iloc[0] else "Le délai change peu les absences ; l'âge et le SMS restent des pistes à tester."

PAGE = r"""<!doctype html><html lang="fr"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rendez-vous médicaux manqués · Synthèse</title>
<style>
:root{--marine:#0F4C69;--corail:#1D6E91;--teal:#2BA9A0;--gris:#B8C2CF;--ink:#1F2937;--mute:#6B7280;--fond:#F5F6F8;--trait:#E3E7EC}
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:var(--ink);background:var(--fond);line-height:1.5}
.wrap{max-width:1500px;margin:0 auto;padding:0 22px}
header{background:linear-gradient(135deg,#0F4C69,#1D6E91);color:#fff;padding:22px 0 26px}
.hero{display:grid;grid-template-columns:1.1fr 1.5fr;gap:34px;align-items:center}
.kick{font-size:.8rem;letter-spacing:.08em;text-transform:uppercase;opacity:.7}
.big{font-size:clamp(2.6rem,6vw,4rem);font-weight:800;line-height:1;color:#A8D8EE;margin:6px 0 2px;letter-spacing:-.02em}
h1{font-size:clamp(1.1rem,2.2vw,1.45rem);line-height:1.25;margin:0 0 10px;font-weight:700}
.prob{margin:0 0 8px;max-width:560px;opacity:.9;font-size:.92rem}
.meta{font-size:.8rem;opacity:.6}
.cases{display:flex;gap:10px;justify-content:flex-end}
.cases i{display:block;width:clamp(36px,7vw,68px);aspect-ratio:1;border-radius:12px;background:rgba(255,255,255,.18)}
.cases i.x{background:var(--corail)}
.legende{font-size:.85rem;opacity:.75;text-align:right;margin-top:10px}
.chiffres{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
.chiffres div{padding:16px 20px;border-radius:12px;background:#fff;border-top:5px solid var(--marine);box-shadow:0 2px 8px rgba(15,42,74,.08)}
.chiffres div.c{border-top-color:var(--corail)}.chiffres div.t{border-top-color:var(--teal)}
.chiffres b{display:block;white-space:nowrap;font-size:clamp(1.25rem,2.1vw,1.7rem);line-height:1.1;color:var(--marine);font-weight:800}.chiffres .c b{color:var(--corail)}
.chiffres span{font-size:.85rem;color:var(--mute)}
.grille{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:20px 0 16px}
section{background:#fff;border-radius:12px;padding:18px 18px;border-top:5px solid var(--marine);box-shadow:0 2px 8px rgba(15,42,74,.06)}
section.o{border-top-color:var(--corail)}section.v{border-top-color:var(--teal)}
h2{font-size:1.12rem;line-height:1.25;margin:0 0 6px;color:var(--marine);font-weight:800}
section>p{margin:0 0 10px;color:#374151;font-size:.86rem}
.ligne{display:grid;grid-template-columns:130px 1fr 56px;gap:10px;align-items:center;margin:9px 0}
.ligne.p{grid-template-columns:80px 1fr 62px}
.nom{font-weight:600;font-size:.9rem}.nom small{display:block;font-weight:400;color:var(--mute);font-size:.74rem}
.piste{background:#EEF1F5;border-radius:6px;height:24px;overflow:hidden}
.barre{height:100%;border-radius:5px;transform-origin:left;animation:grow .8s ease-out both}
.marine{background:var(--marine)}.teal{background:var(--teal)}.corail{background:var(--corail)}.gris{background:var(--gris)}
.val{font-weight:700;text-align:right}
h3{font-size:.86rem;margin:16px 0 2px;color:var(--mute);font-weight:600}
.petit{font-size:.82rem;color:var(--mute)}
.act{margin:0;padding:0;list-style:none}.act li{margin:0 0 14px;padding-left:14px;border-left:4px solid var(--corail)}
.act b{display:block}.act span{display:block;font-size:.86rem;color:var(--mute)}
.verif{font-size:.88rem;color:#374151;margin:0 0 18px}
.liens{display:flex;gap:10px;flex-wrap:wrap;margin:0 0 14px}
.liens a{padding:9px 16px;border-radius:8px;text-decoration:none;font-weight:600;font-size:.9rem;border:1px solid var(--marine);color:var(--marine)}
.liens a.p{background:var(--marine);color:#fff}
.lim{font-size:.76rem;color:var(--mute);padding:0 0 28px;margin:0}
svg{width:100%;height:auto;display:block}.ax{font-size:13.5px;fill:#6B7280}.vl{font-size:14px;font-weight:800;fill:#0F2A4A}.cv{font-size:15px;font-weight:800}
.anneau{max-width:150px;margin-left:auto}
.qu{font-size:.74rem;font-weight:800;letter-spacing:.05em;text-transform:uppercase;color:var(--corail);margin:0 0 6px}section.v .qu{color:var(--teal)}
.alerte{background:#DCEBF4;color:#0F4C69;font-weight:800;padding:1px 6px;border-radius:4px}
.concl{background:#E3F0F7;color:var(--ink);border-left:6px solid var(--marine);border-radius:12px;padding:18px 24px;margin:0 0 16px;display:grid;grid-template-columns:auto 1fr;gap:20px;align-items:center}
.concl b.t{font-size:.8rem;letter-spacing:.08em;text-transform:uppercase;color:var(--marine)}
.concl p{margin:0;font-size:1.02rem;line-height:1.5}.concl strong{color:var(--marine);background:#C5DAF0;padding:1px 6px;border-radius:4px}
.prop{margin:0 0 16px}
.pistes{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;margin-top:14px}
.idee{background:linear-gradient(160deg,#E3F0F7,#fff);border:1px solid #C9E0EC;border-top:5px solid #1D6E91;border-radius:14px;padding:18px 20px;box-shadow:0 2px 6px #1D6E9122}
.idee .num{display:flex;align-items:center;justify-content:center;width:36px;height:36px;border-radius:50%;background:#1D6E91;color:#fff;font-weight:800;font-size:1.05rem;margin-bottom:12px;box-shadow:0 2px 5px #1D6E9155}
.idee b{display:block;font-size:1.08rem;color:#0F4C69;margin-bottom:6px}
.idee p{margin:0 0 10px;font-size:.92rem;line-height:1.5;color:#1F2937}
.idee .mes{display:block;font-size:.84rem;color:var(--mute);border-top:1px dashed #A9CBDD;padding-top:8px}
@media(max-width:900px){.pistes{grid-template-columns:1fr}}
@keyframes grow{from{transform:scaleX(0)}to{transform:none}}
@media(max-width:1100px){.grille{grid-template-columns:1fr 1fr}.hero{grid-template-columns:1fr}}
@media print{@page{size:A4 landscape;margin:8mm}body{background:#fff}.liens{display:none}}
@media(max-width:700px){.grille,.chiffres,.hero{grid-template-columns:1fr}.cases,.legende{justify-content:flex-start;text-align:left}.ligne{grid-template-columns:110px 1fr 54px}}
@media(prefers-reduced-motion:reduce){.barre{animation:none}}
/* ---- Même style que le tableau de bord : cadres fins, plus d'espace, vert en touche vive ---- */
body{background:#F6F9FB}
.big{color:#7FE3D8}
section{border-top:0!important;box-shadow:0 1px 3px #0d3b5522;border-radius:12px;padding:22px 24px}
section .idee{background:transparent!important;border:0!important;border-radius:0!important;box-shadow:none!important;padding:10px 4px!important}
section .idee .num{background:#2BA9A0!important;box-shadow:none!important}
.grille{gap:26px}
</style>
<header><div class="wrap hero">
<div><div class="kick">Analyse de données de santé · Habiba El Bali</div>
<div class="big">1 sur __SUR__</div>
<h1>des rendez-vous médicaux ne sont pas honorés</h1>
<p class="prob">Chaque rendez-vous manqué est un créneau perdu pour le patient, pour l'équipe soignante et pour ceux qui attendaient une place. Qui s'absente, et que faire ?</p>
<div class="meta">__NRDV__ rendez-vous · du __PERIODE__ · données publiques (système de santé brésilien)</div></div>
<div class="chiffres">
<div class="c"><b>__NABS__</b><span>rendez-vous manqués sur __NRDV__ (soit __TAUX__ %)</span></div>
<div><b>__D0__ % → __D3__ %</b><span>d'absence : rendez-vous le jour même, puis plus d'un mois à l'avance</span></div>
<div class="t"><b>__DELAI__ jours</b><span>entre la prise du rendez-vous et la consultation, en moyenne</span></div>
</div>
</div></header>

<main class="wrap">
<div class="grille">
<section class="o"><div class="qu">Le délai d'attente change-t-il les absences ?</div><h2>__TITRE_DELAI__</h2><p>__TEXTE_DELAI__</p>__COURBE__</section>
<section><div class="qu">Qui s'absente le plus ?</div><h2>__TITRE_AGE__</h2><p>__TEXTE_AGE__</p>__CARTE__<p class="petit" style="margin-top:8px">Plus la case est foncée, plus on s'absente. Taux en %.</p></section>
<section class="v"><div class="qu">Le SMS de rappel réduit-il les absences ?</div><h2>Le SMS : une comparaison trompeuse</h2>
<p>Au total, les rendez-vous avec SMS sont plus souvent manqués (__SMSAVEC__ % contre __SMSSANS__ %). <span class="alerte">C'est trompeur</span> : les SMS partent surtout pour les rendez-vous lointains, où l'on s'absente déjà plus. <b>__PHRASE_EGAL__</b></p>
__ECARTS__
<p class="petit" style="margin-top:10px">Pour les rendez-vous à plus de 7 jours, un calcul qui tient compte de l'âge et des autres facteurs donne __SSANS__ % d'absences sans SMS contre __SAVEC__ % avec. Cela ne prouve pas que le SMS agit : il faut le tester.</p></section>
</div>

<section class="o prop"><div class="qu">Que faire ?</div><h2>Ce que je propose</h2>
<p>Trois idées à essayer, puis à vérifier avant de les généraliser.</p>
<div class="pistes">
<div class="idee"><span class="num">1</span><b>Un rappel renforcé</b><p>Pour les rendez-vous pris plus d'une semaine à l'avance : ils représentent __PARTLOIN__ % des rendez-vous, avec les taux d'absence les plus élevés.</p><span class="mes">À mesurer : deux groupes tirés au hasard (avec et sans rappel), comparés sur le taux d'absence.</span></div>
<div class="idee"><span class="num">2</span><b>Une liste d'attente</b><p>Pour proposer vite un créneau libéré à un autre patient, au lieu de le perdre. Environ 1 rendez-vous sur __SUR__ n'est pas honoré : des créneaux se libèrent.</p><span class="mes">À mesurer : la part des créneaux libérés qui sont réattribués.</span></div>
<div class="idee"><span class="num">3</span><b>Tester le SMS</b><p>L'envoyer à un groupe tiré au hasard, puis comparer les absences avec le groupe sans SMS, car ces données ne permettent pas de conclure.</p><span class="mes">À mesurer : l'écart de taux d'absence entre les deux groupes.</span></div>
</div></section>

<div class="concl"><b class="t">En résumé</b><p>__CONCLUSION__</p></div>
<div class="liens"><a class="p" href="index.html">Tableau de bord détaillé</a><a href="https://github.com/habibaelbali/missed_appointment">Code et notebook sur GitHub</a></div>
<p class="lim"><b>Limites :</b> données brésiliennes sur environ 6 semaines, non transposables telles quelles à un hôpital français. Ce sont des liens observés, pas des causes. Un modèle statistique, qui compare des rendez-vous de profil comparable, confirme que le délai est le facteur le plus lié aux absences (détail dans le tableau de bord).<br><b>Source :</b> jeu de données public Kaggle · Python, SQL, pandas.</p>
</main></html>"""

rep = {
    "__SUR__": str(sur), "__ANNEAU__": svg_anneau(), "__COURBE__": svg_courbe(), "__CARTE__": svg_carte(), "__ECARTS__": svg_ecarts(), "__NRDV__": milliers(n_rdv), "__NABS__": milliers(n_abs),
    "__PERIODE__": periode, "__TAUX__": fr(t_glob), "__D0__": fr(d_.iloc[0]), "__D3__": fr(d_.iloc[-1]),
    "__DELAI__": fr(delai_moyen, 0),
    "__TITRE_DELAI__": titre_delai, "__TEXTE_DELAI__": texte_delai, "__BARRES_DELAI__": barres_delai,
    "__TITRE_AGE__": titre_age, "__TEXTE_AGE__": texte_age, "__BARRES_AGE__": barres_age,
    "__PHRASE_EGAL__": phrase_egal, "__CONCLUSION__": conclusion, "__SMSAVEC__": fr(float(sms_brut.get(1, 0))), "__SMSSANS__": fr(float(sms_brut.get(0, 0))), "__SMS_PREMIER__": sms_premier, "__TITRE_EGAL__": titre_egal, "__SMS_EGAL__": sms_egal,
    "__SSANS__": fr(M["sms_sans"]), "__SAVEC__": fr(M["sms_avec"]),
    "__PARTLOIN__": fr(part_loin, 0),
}
sortie = PAGE
for k, v in rep.items():
    sortie = sortie.replace(k, v)
SORTIE.parent.mkdir(exist_ok=True)
SORTIE.write_text(sortie, encoding="utf-8")
print("Page écrite :", SORTIE)
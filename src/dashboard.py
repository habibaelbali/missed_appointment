"""Mon tableau de bord sur les rendez-vous médicaux manqués.

Ce script lit le CSV Kaggle, refait le même nettoyage que dans mon notebook,
puis écrit la page docs/index.html.
Pour le lancer, depuis le dossier du projet :  python src/dashboard.py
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
# ---------- 3. Je prépare les données et je construis la page web ----------
import json

# Je rattache chaque rendez-vous à sa semaine (du lundi au dimanche) pour la courbe
df["semaine"] = df["date_rdv"].dt.to_period("W-SUN").dt.start_time
semaines = sorted(df["semaine"].drop_duplicates())
idx_sem = {s: i for i, s in enumerate(semaines)}

# Je regroupe les données : une ligne par combinaison âge x délai x aide x SMS x semaine.
# La page web recalcule ses filtres à partir de ce tableau
cube = (df.groupby(["tranche_age", "tranche_delai", "aide", "sms", "semaine"], observed=True)["absent"]
          .agg(n="count", x="sum").reset_index())
CUBE = [{"a": str(r.tranche_age), "d": str(r.tranche_delai), "h": int(r.aide), "s": int(r.sms),
         "w": idx_sem[r.semaine], "n": int(r.n), "x": int(r.x)} for r in cube.itertuples()]

# Pour la boîte à moustaches : médiane, quartiles et moyenne du délai,
# séparément pour les présents et les absents
def stats(serie):
    if len(serie) == 0:
        return None
    q = serie.quantile([.05, .25, .5, .75, .95]).tolist()
    return {"p5": q[0], "q1": q[1], "med": q[2], "q3": q[3], "p95": q[4],
            "moy": float(serie.mean()), "n": int(len(serie))}

BOX = {}
groupes_age = [("Tous âges", df)] + [(str(a), df[df["tranche_age"] == a]) for a in df["tranche_age"].cat.categories]
for nom, sous in groupes_age:
    BOX[nom] = {"present": stats(sous.loc[sous["absent"] == 0, "delay_days"]),
                "absent": stats(sous.loc[sous["absent"] == 1, "delay_days"])}

# Résultats de la régression logistique (calculée dans la section 3 de head.py, contrôlée contre mon notebook)
NOMS_MODELE = {
    "delai 1-7 jours": "Délai : 1 à 7 jours (vs jour même)", "delai 8-30 jours": "Délai : 8 à 30 jours (vs jour même)",
    "delai Plus de 30 jours": "Délai : plus de 30 jours (vs jour même)", "age_10ans": "Âge : +10 ans",
    "sms": "SMS de rappel reçu", "aide": "Aide sociale", "hypertension": "Hypertension", "diabete": "Diabète",
    "alcool": "Alcoolisme", "handicap": "Handicap", "homme": "Sexe : homme (vs femme)",
    "jour Tuesday": "Jour : mardi (vs lundi)", "jour Wednesday": "Jour : mercredi (vs lundi)",
    "jour Thursday": "Jour : jeudi (vs lundi)", "jour Friday": "Jour : vendredi (vs lundi)",
}
lignes_or = sorted(({"nom": NOMS_MODELE[k], "cle": k, "or": round(v[0], 3), "bas": round(v[1], 3), "haut": round(v[2], 3)}
                    for k, v in MOD["or"].items()), key=lambda z: -z["or"])
NOMS_EFFETS = dict(NOMS_MODELE, sms="SMS de rappel reçu")
effets = sorted(({"nom": NOMS_EFFETS[k], "cle": k, "pts": round(float(v), 1)} for k, v in MOD["effets"].items()),
                key=lambda z: -abs(z["pts"]))
PREV = {}
for _cle, _col in (("alcool", "Alcoholism"), ("aide", "aide")):
    if _col in df.columns:
        PREV[_cle] = round(float((df[_col] > 0).mean() * 100), 1)
MODELE_DONNEES = {
    "effets": effets, "prev": PREV,
    "n": int(MOD["n"]), "auc": round(float(MOD["auc"]), 3), "auc_test": round(float(MOD["auc_test"]), 3),
    "or": lignes_or, "brut": [float(x) for x in par_delai["mean"]], "pred": [round(float(x), 1) for x in MOD["delai"]],
    "sms_sans": round(float(MOD["sms_sans"]), 1), "sms_avec": round(float(MOD["sms_avec"]), 1),
}

DONNEES = {
    "ages": [str(a) for a in df["tranche_age"].cat.categories],
    "delais": [str(d) for d in df["tranche_delai"].cat.categories],
    "semaines": [pd.Timestamp(s).strftime("%d/%m") for s in semaines],
    "patients": int(df["PatientId"].nunique()),
    "periode": f'{df["date_rdv"].min():%d/%m/%Y} au {df["date_rdv"].max():%d/%m/%Y}',
    "cube": CUBE, "box": BOX, "modele": MODELE_DONNEES,
}

MODELE = r"""<!doctype html><html lang="fr"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rendez-vous médicaux manqués · Tableau de bord</title>
<style>
*{box-sizing:border-box} body{margin:0;font-family:system-ui,-apple-system,sans-serif;background:#F5F6F8;color:#1F2937}
header{background:#1D6E91;color:#fff;padding:20px 24px}
.in{max-width:1220px;margin:0 auto} header h1{margin:0;font-size:1.4rem}
header p{margin:6px 0 0;color:#a5b4c3;font-size:.88rem}
.tags span{display:inline-block;background:#ffffff1c;border-radius:20px;padding:2px 10px;font-size:.75rem;margin:8px 6px 0 0;color:#e2e8f0}
.bar{position:sticky;top:0;z-index:6;background:#fff;box-shadow:0 1px 4px #0002}
.onglets{display:flex;gap:2px;overflow-x:auto;border-bottom:1px solid #e2e8f0}
.onglets button{background:none;border:0;border-bottom:3px solid transparent;padding:12px 16px;font-size:.9rem;color:#475569;cursor:pointer;white-space:nowrap}
.onglets button.on{color:#1D6E91;border-bottom-color:#1D6E91;font-weight:600}
.filtres{display:flex;gap:10px;flex-wrap:wrap;align-items:end;padding:10px 0}
.filtres label{font-size:.68rem;color:#64748b;display:flex;flex-direction:column;gap:3px;text-transform:uppercase;letter-spacing:.04em}
.filtres select,.filtres input{padding:6px;border-radius:6px;border:1px solid #cbd5e1;font-size:.85rem;min-width:130px;background:#fff}
.btn{padding:7px 12px;border-radius:6px;border:0;background:#1D6E91;color:#fff;cursor:pointer;font-size:.82rem}
.btn.l{background:#fff;color:#1D6E91;border:1px solid #cbd5e1}
main{max-width:1220px;margin:0 auto;padding:16px}
.onglet{display:none} .onglet.on{display:block}
.desc{background:#fff;border-left:4px solid #1D6E91;border-radius:6px;padding:10px 14px;margin:0 0 14px;font-size:.9rem;box-shadow:0 1px 2px #0001}
.desc b{color:#1D6E91}
.synth{background:#fff;border-radius:10px;padding:14px 20px;box-shadow:0 1px 2px #0001;border-left:5px solid #1D6E91;margin-bottom:14px}
.synth ol{margin:6px 0 0 18px;padding:0;line-height:1.7}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin-bottom:14px}
.kpi{background:#fff;border-radius:10px;padding:14px 16px;box-shadow:0 1px 2px #0001;border-top:4px solid #9CC4DA}
.kpi.o{border-top-color:#1D6E91} .kpi small{color:#64748b;font-size:.7rem;text-transform:uppercase;letter-spacing:.04em}
.kpi{position:relative}
.kpi i{position:absolute;top:10px;right:12px;width:18px;height:18px;border-radius:50%;background:#e2e8f0;color:#475569;font:700 .7rem/18px sans-serif;text-align:center;cursor:help}
.kpi em{display:none;position:absolute;z-index:6;top:34px;left:6px;right:6px;background:#1D6E91;color:#fff;font-style:normal;font-size:.76rem;line-height:1.4;padding:9px 11px;border-radius:8px;box-shadow:0 6px 18px #0003}
.kpi i:hover+em,.kpi i:focus+em{display:block}
.faits{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin-bottom:14px}
.fait{background:#fff;border-radius:10px;padding:14px 16px;box-shadow:0 1px 2px #0001;border-left:5px solid #1D6E91}
.fait small{color:#64748b;font-size:.7rem;text-transform:uppercase;letter-spacing:.04em}
.fait small{display:block;margin-bottom:6px;min-height:2.3em}
.fait .vd{margin:0;display:inline-block;color:#fff}
.fait b{display:block;font-size:1.3rem;margin:4px 0 2px;color:#1D6E91;line-height:1.15}
.fait span{font-size:.82rem;color:#334155;line-height:1.35;display:block}
.enjeu{background:#fff;border-left:5px solid #1D6E91;border-radius:6px;padding:10px 14px;margin:0 0 14px;font-size:.92rem;box-shadow:0 1px 2px #0001}
.bandeau{background:#1D6E91;color:#fff;font-weight:700;font-size:.95rem;padding:8px 14px;border-radius:6px;margin:6px 0 10px}
.bloc2{display:grid;grid-template-columns:minmax(0,1fr) 290px;gap:14px;margin-bottom:14px;align-items:start}
.bloc2>.carte{margin:0}
.cote{background:#fff;border-radius:12px;padding:14px 16px;box-shadow:0 1px 2px #0001;border-left:5px solid #2BA9A0}
.cote h4{margin:0 0 6px;font-size:.92rem;color:#1D6E91;text-decoration:underline;text-decoration-color:#2BA9A0;text-underline-offset:3px}
.cote ul{margin:0;padding-left:16px;font-size:.84rem;line-height:1.5}.cote li{margin-bottom:6px}
.bloc2 .kpis{grid-template-columns:repeat(5,1fr);gap:8px}.bloc2 .kpi{padding:12px 10px}.bloc2 .kpi b{font-size:1.45rem}.bloc2 .kpi i{right:6px;top:6px}
.bloc2 .faits{grid-template-columns:repeat(3,1fr)}
.bloc2 .grille.trois{grid-template-columns:repeat(3,minmax(0,1fr))}.bloc2 .grille.trois .carte{padding:10px}
.bloc2 .kpi small{display:block;padding-right:14px;font-size:.64rem}
@media(max-width:900px){.bloc2 .kpis,.bloc2 .faits{grid-template-columns:repeat(2,1fr)}.bloc2{grid-template-columns:1fr}}
.qr{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px;margin:10px 0 14px}
.qa{background:#f8fafc;border-radius:8px;padding:10px 12px;border-left:4px solid #9CC4DA}
.qa h4{margin:0 0 4px;font-size:.88rem;color:#1D6E91}
.qa p{margin:0;font-size:.84rem;line-height:1.45}
.vd{display:inline-block;font-size:.7rem;font-weight:700;padding:1px 8px;border-radius:10px;margin-right:6px;color:#fff;background:#1D6E91;vertical-align:1px}
.vd.n{background:#64748b} .vd.p{background:#1D6E91}
.concl{background:#fff;border-radius:10px;padding:16px 20px;box-shadow:0 1px 2px #0001;border-top:4px solid #1D6E91;margin-bottom:14px}
.concl h3{margin:0;font-size:1.05rem}
.fin{background:#1D6E91;color:#fff;border-radius:8px;padding:12px 16px;font-size:.92rem;line-height:1.5}
.concl .act{margin:10px 0 0;padding-left:18px;font-size:.86rem;line-height:1.6}
details.plus{background:#fff;border-radius:10px;padding:10px 16px;box-shadow:0 1px 2px #0001;margin-bottom:14px;font-size:.88rem}
details.plus summary{cursor:pointer;font-weight:600;color:#1D6E91}
details.plus p{margin:8px 0 0;line-height:1.55}
.kpi b{display:block;font-size:1.8rem;margin-top:2px} .kpi span{font-size:.76rem;color:#64748b}
.grille{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:14px;margin-bottom:14px}
.trois{grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}
.carte{background:#fff;border-radius:12px;padding:14px 16px;box-shadow:0 1px 2px #0001}
.carte h3{margin:0;font-size:.98rem} .carte .q{margin:2px 0 8px;font-size:.78rem;color:#64748b}
.carte .note{margin:8px 0 0;font-size:.8rem;background:#E3F0F7;border-radius:6px;padding:6px 10px}
svg{width:100%;height:auto;display:block} svg text{font-size:11px;fill:#334155}
.lg{font-size:.76rem;color:#475569} .lg i{display:inline-block;width:10px;height:10px;margin:0 4px 0 10px;border-radius:2px}
.bloc{background:#fff;border-radius:10px;padding:14px 20px;box-shadow:0 1px 2px #0001;font-size:.9rem;line-height:1.55}
.bloc ul{margin:4px 0 8px 18px;padding:0}
.tw{max-height:520px;overflow:auto}
table.d{border-collapse:collapse;width:100%;font-size:.84rem} table.d th,table.d td{border-bottom:1px solid #e2e8f0;padding:6px 8px;text-align:left}
table.d th{color:#475569;font-size:.72rem;text-transform:uppercase;position:sticky;top:0;background:#f8fafc;cursor:pointer;user-select:none}
table.d td.num{text-align:right;font-variant-numeric:tabular-nums}
.hyp{margin:8px 0 0;font-size:.78rem;color:#64748b}
.cnt{font-size:.78rem;color:#64748b;margin-top:6px}
footer{text-align:center;color:#64748b;font-size:.8rem;padding:20px 16px}
#tip{position:fixed;pointer-events:none;background:#1F2937;color:#fff;padding:6px 10px;border-radius:6px;font-size:12px;display:none;z-index:9}
@media print{.bar{position:static}.onglets,.btn{display:none}.onglet{display:block!important}body{background:#fff}}

header{padding:10px 24px}header h1{font-size:1.15rem}header p{display:none}.tags{display:inline}.tags span{margin:0 8px 0 0}
.onglets button{padding:8px 14px}.filtres{padding:6px 0}
main{padding:10px 16px}
.g4,.g3{display:grid;gap:12px;height:min(calc(100vh - 225px),720px);min-height:540px}.g3{height:min(calc(100vh - 225px),520px)}
.g4{grid-template-columns:1fr 1fr;grid-template-rows:1fr 1fr}
.g3{grid-template-columns:1fr 1fr;grid-template-rows:1fr}
.g4.gm .forest{grid-row:span 2}
.cc{background:#fff;border-radius:12px;padding:10px 14px;box-shadow:0 1px 2px #0001;display:flex;flex-direction:column;min-height:0;overflow:hidden;border-top:4px solid #1D6E91}
.cc .ct{font-weight:800;color:#1D6E91;font-size:.95rem;margin-bottom:2px}
.cc .q{margin:0 0 4px;font-size:.72rem;color:#64748b}
.cc svg{flex:1 1 0;min-height:0;width:100%;height:100%}
.cc .note{display:none}
.cc .lg{font-size:.72rem}
.ak{margin:6px 0 0;padding-left:16px;font-size:.78rem;line-height:1.4;border-top:1px solid #e2e8f0;padding-top:6px;flex:none}
.ak li{margin-bottom:3px}.ak li:nth-child(n+3){display:none}
.g4.gm .forest .ak li:nth-child(n+3){display:list-item}
.cc .auc{flex:none;align-items:center;justify-content:flex-start;gap:16px;padding:2px 0}.cc .auc .gros{font-size:2.2rem}.gt{font-size:.8rem;line-height:1.4;color:#334155}#c-auc{display:none}.g4.gm{grid-template-rows:1fr auto}
.ov{display:grid;gap:10px;grid-template-rows:auto auto auto}
.ovk{display:grid;grid-template-columns:1fr 280px;gap:12px;align-items:start}
.ovk .kpis{grid-template-columns:1.35fr 1fr 1fr 1fr;gap:8px;margin:0}.kpi.grand b{font-size:2.3rem!important;color:#1D6E91}.kpi.v{border-top-color:#2BA9A0}.ovk .kpi{padding:10px}.ovk .kpi b{font-size:1.4rem}
.ovk .cote{padding:8px 12px}.ovk .cote li:nth-child(n+4){display:none}
.ovm{display:grid;grid-template-columns:1.15fr 1fr;gap:12px;height:min(calc(100vh - 400px),500px);min-height:380px}
.frow{display:grid;grid-template-columns:minmax(0,1.3fr) minmax(0,1fr) 92px;gap:10px;align-items:center;padding:9px 0;border-bottom:1px solid #eef1f5}.fv{white-space:nowrap}.frow:last-child{border:0}.fn b{display:block;color:#1D6E91;font-size:.95rem}.fn span{font-size:.76rem;color:#64748b;line-height:1.3}.fb{background:#F1F4F8;border-radius:5px;height:20px;position:relative}.fb i{position:absolute;top:0;height:100%;border-radius:4px}.fb u{position:absolute;left:50%;top:-3px;bottom:-3px;width:2px;background:#64748b;z-index:1}.frow.top .fn b{font-size:1.1rem}.frow.top .fb{height:26px}.frow.top .fv{font-size:1.15rem}.fv{font-weight:800;color:#1F2937;text-align:right;font-size:.95rem}
.ovm .faits{display:block;grid-template-columns:repeat(3,1fr);gap:8px;margin:0;flex:1;overflow:visible;align-content:start}.ovk .kpi small{letter-spacing:0;font-size:.6rem}.ovm .fait{padding:8px 10px}.ovm .fait b{font-size:1.05rem}.ovm .fait span{font-size:.74rem}
.ov .concl{padding:8px 16px;margin:0}.ov .concl h3{font-size:.9rem}.ov .concl .act{margin:4px 0 0;font-size:.8rem;line-height:1.4;display:flex;gap:26px;padding-left:18px}
@media(max-width:1000px){.g4,.g3,.ovm,.ovk{grid-template-columns:1fr;height:auto}.g4{grid-template-rows:none}.cc svg{height:auto}.ov{height:auto}.g4.gm .forest{grid-row:auto}}

header{padding:7px 24px}header h1{font-size:1.05rem}header h1 small{font-size:.74rem;font-weight:400;opacity:.8;margin-left:10px}
.hd{display:flex;justify-content:space-between;align-items:center;gap:14px}
.vc{color:#fff;font-weight:700;text-decoration:none;background:#1D6E91;padding:4px 14px;border-radius:14px;font-size:.78rem;white-space:nowrap}
.filtres{padding:4px 0;gap:8px}.filtres label{font-size:.6rem}.filtres select{padding:3px 5px;min-width:110px;font-size:.8rem}.btn{padding:5px 11px}
.onglets button{padding:6px 14px}
.ov{display:flex;flex-direction:column;gap:8px;height:calc(100vh - 190px);min-height:480px;max-height:820px}.ovm .ak li:nth-child(n+2){display:none}@media(max-height:800px){.ovm .cc>p.q:last-child{display:none}.ovm .cc:first-child>p.q{font-size:.68rem;margin:0}.ovm .fn b{font-size:.9rem}.frow{padding:4px 0!important}}
.ovk{display:block}
.ovk .kpis{grid-template-columns:1.3fr 1fr 1fr 1fr;gap:8px;margin:0}
.ovk .kpi{padding:8px 12px}.ovk .kpi b{font-size:1.3rem;margin-top:0}.kpi.grand b{font-size:2rem!important}.ovk .kpi span{font-size:.72rem}.ovk .kpi small{display:block;padding-right:16px}
.ra{background:#fff;border-radius:10px;border-left:5px solid #2BA9A0;padding:6px 14px;font-size:.84rem;display:flex;gap:18px;align-items:baseline;box-shadow:0 1px 2px #0001}
.ra>b{color:#1D6E91;white-space:nowrap}.ra ul{display:flex;gap:2px 28px;list-style:none;margin:0;padding:0;flex-wrap:wrap}.ra li{margin:0}
.ovm{flex:1;min-height:0;height:auto!important;display:grid;grid-template-columns:1.1fr 1fr;gap:10px}
.ovm .cc{padding:8px 12px}
.frow{padding:6px 0!important}
.ov .concl{padding:6px 14px}
.auc{display:flex;gap:28px;align-items:flex-end;padding:8px 4px}.auc .gros{font-size:2.4rem;font-weight:800;color:#1D6E91;line-height:1}.auc .gl{font-size:.8rem;color:#64748b;margin-top:4px}
/* ---- Mise en page plus aérée ---- */
header{padding:20px 24px 18px}
header h1{font-size:1.35rem;line-height:1.3}
header h1 small{display:block;margin:6px 0 0;font-size:.85rem}
.vc{padding:7px 16px;font-size:.85rem;background:#fff;color:#1D6E91}
.cc{border-top-color:#6FA8C7}
.onglets button{padding:13px 22px;font-size:.95rem}
main{padding:22px 20px 34px}
.filtres{background:#fff;border-radius:12px;box-shadow:0 1px 3px #0001;padding:14px 20px;margin:0 0 22px;display:flex;flex-wrap:wrap;gap:12px 28px;align-items:flex-end}
.filtres .ft{display:flex;flex-direction:column;gap:3px;min-width:180px;max-width:210px}
.filtres .ft b{color:#1D6E91;font-size:1rem}
.filtres .ft span{font-size:.78rem;color:#64748b;line-height:1.3}
.filtres .fch{display:flex;flex-wrap:wrap;gap:14px;align-items:flex-end}
.filtres label{font-size:.7rem}
.filtres select{padding:8px;min-width:130px;font-size:.9rem}
.btn{padding:9px 15px;font-size:.88rem}
.ov{height:auto;max-height:none;min-height:0;gap:18px}
.ovk .kpis{gap:16px}
.ovk .kpi{padding:16px 18px}
.ovk .kpi b{font-size:1.5rem;margin-top:4px}
.kpi.grand b{font-size:2.3rem!important}
.ovk .kpi small{font-size:.68rem}
.ovk .kpi span{font-size:.8rem;display:block;margin-top:2px}
.ra{padding:14px 18px;font-size:.9rem}
.ovm{flex:none;min-height:440px;gap:18px}
.cc{padding:16px 20px}
.frow{padding:11px 0!important}
.ov .concl{padding:16px 22px}
.ov .concl h3{font-size:1.05rem}
.concl .sous{margin:4px 0 0;font-size:.82rem;color:#64748b}
.ov .concl .act{margin:10px 0 0;font-size:.9rem;line-height:1.5;gap:34px}
.g4,.g3{height:auto;min-height:620px;gap:18px}
.g3{min-height:520px}
/* ---- Couleurs plus vives, filtres et "À retenir" ---- */
header{background:linear-gradient(135deg,#0F4C69,#1D6E91)}
.onglets button.on{border-bottom-width:4px}
.kpi.grand{background:linear-gradient(135deg,#0F4C69,#1D6E91);border-top-color:#0F4C69}
.kpi.grand small,.kpi.grand span{color:#D6E9F3}
.kpi.grand b{color:#fff!important}
.kpi.grand i{background:#ffffff33;color:#fff}
.kpi.o{border-top-color:#1D6E91}.kpi.v{border-top-color:#2BA9A0}
.cc{border-top-color:#1D6E91}
.filtres{flex-direction:column;align-items:stretch;gap:14px;padding:18px 22px}
.filtres .ft{flex-direction:row;flex-wrap:wrap;align-items:baseline;gap:4px 16px;min-width:0;max-width:none}
.filtres .ft b{font-size:1.1rem;white-space:nowrap}
.filtres .ft span{font-size:.85rem;max-width:none}
.filtres .fch{gap:14px 16px}
#reset{margin-left:auto}
.ra{background:#E3F0F7;border-left:5px solid #1D6E91;box-shadow:none;align-items:center;gap:22px;padding:16px 22px}
.ra>b{background:#1D6E91;color:#fff;padding:6px 16px;border-radius:20px;font-size:.85rem}
.ra ul{flex-direction:column;gap:7px}
.ra li{font-size:.95rem;color:#16283D;line-height:1.45}
.ra li b{color:#0F4C69}
/* ---- Onglets : graphiques plus grands et textes plus lisibles ---- */
.onglets button:focus{outline:none}
.cc .ct{font-size:1.05rem}
.cc .q{font-size:.85rem;line-height:1.4;margin-bottom:10px}
.cc svg text{font-size:12.5px}
.g4:not(.gm) .cc svg,.g3 .cc svg{flex:none;height:auto;min-height:0}
.g4:not(.gm) .cc,.g3 .cc{padding:18px 22px}
.ak{font-size:.9rem;line-height:1.5;margin-top:12px;padding-top:10px}
.ak li{margin-bottom:5px}
.cc .lg{font-size:.82rem;margin-bottom:4px}
.cc .auc .gros{font-size:2.6rem}.gt{font-size:.9rem}
.desc{font-size:.95rem;line-height:1.5;padding:12px 18px!important;margin:0 0 16px!important}
.g4.gm .forest .ak li:nth-child(n+3){display:list-item}
#g-forest{flex:none;height:auto}
#g-forest text{font-size:14px}
/* ---- Version épurée : cadres seulement pour les chiffres clés (KPI), le reste sans cadre ni trait ---- */
body{background:#F6F9FB}
body .cc,body .carte,body .bloc,body .concl,body details.plus,body .fait,body .cote,body .synth,body .enjeu,body .desc,body .qa{background:transparent;box-shadow:none;border-radius:0;border:0}
body .cc,body .carte{background:#fff;box-shadow:0 1px 3px #0d3b5522;border-radius:12px;padding:20px 22px}
body .concl{padding:26px 6px 10px}
body .ov{gap:30px}
body .ovm{gap:40px}
body .g4,body .g3{gap:40px}
body .filtres{background:transparent;box-shadow:none;border-radius:0;border:0;border-bottom:2px solid #CFE0EA;padding:6px 0 20px;margin-bottom:28px}
body .ak{border-top:0}
body .kpi,body .kpi.o,body .kpi.v{background:#fff;box-shadow:0 1px 3px #0d3b5522;border-radius:12px;border:0;border-top:4px solid #9CC4DA;padding:16px 18px}
body .kpi b{color:#1D6E91}
body .kpi.grand{background:#1D6E91;border-top-color:#2BA9A0}
body .kpi.grand small,body .kpi.grand span{color:#e6f1f7}
body .kpi.grand b{color:#8FE3DA!important;font-size:2.4rem!important}
body .concl .piste{background:transparent;border:0;border-radius:0;box-shadow:none;padding:10px 4px}
body .concl .piste .num{background:#2BA9A0;box-shadow:none}
body .ra{box-shadow:none}
body .concl{background:#fff;border:1px solid #CFE0EA;border-radius:12px;padding:24px 28px}
</style>
<header><div class="in hd"><h1>Rendez-vous médicaux manqués : qui s'absente, et dans quelles conditions ? <small>__PERIODE__</small></h1><a class="vc" href="synthese.html">Voir la version courte →</a></div></header>

<div class="bar"><div class="in" style="padding:0 16px">
<div class="onglets" id="onglets">
<button data-t="ov" class="on">Vue d'ensemble</button><button data-t="da">Délai et âge</button>
<button data-t="sa">SMS et aide</button><button data-t="me">Méthode et modèle</button></div>
</div></div>

<main>
<div class="filtres"><div class="ft"><b>Filtrer les rendez-vous</b><span>Les chiffres et les graphiques de la page se mettent à jour.</span></div><div class="fch">
<label>Tranche d'âge<select id="f-age"></select></label>
<label>Délai d'attente<select id="f-delai"></select></label>
<label>Aide<select id="f-aide"><option value="">Tous</option><option value="1">Avec aide</option><option value="0">Sans aide</option></select></label>
<label>SMS de rappel<select id="f-sms"><option value="">Tous</option><option value="1">SMS reçu</option><option value="0">Pas de SMS</option></select></label>
<label>Semaine du rendez-vous<select id="f-sem"></select></label>
<button class="btn" id="reset">Réinitialiser</button><button class="btn l" id="csv">Exporter (CSV)</button></div></div>
<section class="onglet on" id="t-ov">
<div class="ov">
<div class="ovk"><div class="kpis">
<div class="kpi o grand"><small>Taux d'absence</small><i tabindex="0">i</i><em>Rendez-vous manqués ÷ rendez-vous. C'est l'indicateur principal : 20 % veut dire 1 rendez-vous sur 5 non honoré.</em><b id="k-taux">–</b><span id="k-sur">–</span></div>
<div class="kpi o"><small>Rendez-vous manqués</small><i tabindex="0">i</i><em>Patients qui ne sont pas venus (« No-show » = Oui). Chacun est un créneau perdu pour l'équipe et pour un autre patient.</em><b id="k-abs">–</b><span id="k-abs2">–</span></div>
<div class="kpi o"><small>Délai avec le plus d'absences</small><i tabindex="0">i</i><em>Le délai d'attente où le taux d'absence est le plus élevé dans la sélection (groupes de 30 rendez-vous ou plus).</em><b id="k-haut">–</b><span id="k-haut2">–</span></div>
<div class="kpi v"><small>Délai avec le moins d'absences</small><i tabindex="0">i</i><em>Le délai d'attente où le taux d'absence est le plus bas dans la sélection (groupes de 30 rendez-vous ou plus).</em><b id="k-bas">–</b><span id="k-bas2">–</span></div>
</div></div>
<div class="ra"><b>À retenir</b><ul id="c1"></ul></div>
<div class="ovm"><div class="cc"><div class="ct">Ce qui fait varier le taux d'absence</div><p class="q">À profil comparable (les autres facteurs restent identiques), écart du taux d'absence en points. À droite : plus d'absences. À gauche : moins.</p><div class="faits" id="faits"></div><p class="q" style="margin:6px 0 0">Les autres variables (alcoolisme, diabète, hypertension, sexe, jour de la semaine) sont dans l'onglet « Méthode et modèle ».</p></div>
<div class="cc"><div class="ct">Où se concentrent les absences ?</div><p class="q">Part des rendez-vous (bleu clair) et part des absences (bleu foncé) pour chaque délai.</p><div class="lg"><i style="background:#9CC4DA"></i>Part des rendez-vous<i style="background:#1D6E91"></i>Part des absences</div><svg id="g-part" viewBox="0 0 560 240"></svg><p class="note" id="n-part"></p><ul class="ak" id="c-part"></ul></div><p class="note" id="n-tend" style="display:none"></p></div>
<div class="concl"><style>.pistes{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;margin-top:16px}.piste{background:linear-gradient(160deg,#E3F0F7,#fff);border:1px solid #C9E0EC;border-top:5px solid #1D6E91;border-radius:14px;padding:18px 20px;box-shadow:0 2px 6px #1D6E9122}.piste .num{display:flex;align-items:center;justify-content:center;width:36px;height:36px;border-radius:50%;background:#1D6E91;color:#fff;font-weight:800;font-size:1.05rem;margin-bottom:12px;box-shadow:0 2px 5px #1D6E9155}.piste b{display:block;font-size:1.08rem;color:#0F4C69;margin-bottom:6px}.piste p{margin:0;font-size:.92rem;line-height:1.5;color:#1F2937}@media(max-width:900px){.pistes{grid-template-columns:1fr}}</style><h3>Que faire pour réduire les absences ?</h3><p class="sous">Trois idées à essayer, puis à vérifier avant de les généraliser.</p><div class="pistes"><div class="piste"><span class="num">1</span><b>Un rappel renforcé</b><p>Pour les rendez-vous pris plus d'une semaine à l'avance : ce sont ceux qui sont le plus souvent manqués.</p></div><div class="piste"><span class="num">2</span><b>Une liste d'attente</b><p>Pour proposer vite un créneau libéré à un autre patient, au lieu de le perdre.</p></div><div class="piste"><span class="num">3</span><b>Tester le SMS</b><p>L'envoyer à un groupe tiré au hasard, puis comparer les absences avec le groupe sans SMS.</p></div></div></div>
</div>
</section>

<section class="onglet" id="t-da">
<div class="g4">
<div class="cc"><div class="ct">Le temps d'attente change-t-il les absences ?</div><p class="q">Chaque barre = un délai entre la prise de rendez-vous et la consultation. Plus haut = plus d'absences.</p><svg id="g-delai" viewBox="0 0 560 260"></svg><p class="note" id="n-delai"></p><ul class="ak" id="c-delai"></ul></div>
<div class="cc"><div class="ct">L'âge change-t-il les absences ?</div><p class="q">Chaque barre = une tranche d'âge. Pointillés = taux moyen de la sélection.</p><svg id="g-age" viewBox="0 0 560 260"></svg><p class="note" id="n-age"></p><ul class="ak" id="c-age"></ul></div>
<div class="cc"><div class="ct">Est-ce le délai, ou seulement l'âge ?</div><p class="q">Taux d'absence (%) par âge et par délai. Plus foncé = plus d'absences. Cases de moins de 30 rendez-vous grisées.</p><svg id="g-grille" viewBox="0 0 560 260"></svg><ul class="ak" id="c-grille"></ul></div>
<div class="cc"><div class="ct">Les absents attendent-ils plus longtemps ?</div><p class="q">Boîte = la moitié centrale des rendez-vous, trait = médiane, point = moyenne, moustaches = de 5 % à 95 %. Suit le filtre d'âge.</p><svg id="g-box" viewBox="0 0 560 260"></svg><p class="note" id="n-box" style="display:none"></p><ul class="ak" id="c-box"></ul></div>
</div>
</section>

<section class="onglet" id="t-sa">
<div class="g3">
<div class="cc"><div class="ct">Le SMS réduit-il les absences, à délai égal ?</div><p class="q">Avec et sans SMS, délai par délai. Le jour même, aucun SMS n'est envoyé : une seule barre.</p><div class="lg"><i style="background:#9CC4DA"></i>Pas de SMS<i style="background:#1D6E91"></i>SMS reçu</div><svg id="g-sms" viewBox="0 0 560 240"></svg><p class="note" id="n-sms"></p><ul class="ak" id="c-sms"></ul></div>
<div class="cc"><div class="ct">Les patients avec aide s'absentent-ils plus ?</div><p class="q">Comparaison des deux groupes dans la sélection.</p><svg id="g-aide" viewBox="0 0 560 240"></svg><p class="note" id="n-aide"></p><ul class="ak" id="c-aide"></ul></div>

</div>
</section>

<section class="onglet" id="t-me">
<div class="desc" style="padding:6px 12px;margin:0 0 8px"><b>Méthode et modèle.</b> Un modèle statistique (régression logistique) compare des rendez-vous de profil comparable. Il porte sur tous les rendez-vous : les filtres ne s'appliquent pas ici.</div>
<div class="g4 gm">
<div class="cc forest"><div class="ct">Quelles variables sont liées aux absences ?</div><p class="q">Écart de taux d'absence, en points, quand seule cette variable change et que les autres restent identiques (calculé avec le modèle).</p>
<svg id="g-forest" viewBox="0 0 640 480"></svg><p class="note">Bleu foncé : plus d'absences. Vert : moins d'absences. Gris : écart de moins d'un demi-point. Références : rendez-vous le jour même, femme, lundi. Les odds ratios avec leurs intervalles de confiance sont dans le notebook (section 8).</p><ul class="ak" id="c-forest"></ul></div>
<div class="cc"><div class="ct">À profil comparable, quel taux d'absence selon le délai ?</div><p class="q">Taux observé (bleu clair) et taux prédit par le modèle pour un profil comparable (bleu foncé).</p><div class="lg"><i style="background:#9CC4DA"></i>Observé<i style="background:#1D6E91"></i>Prédit par le modèle</div>
<svg id="g-pred" viewBox="0 0 560 240"></svg><ul class="ak" id="c-pred"></ul></div>
<div class="cc"><div class="ct">Le modèle est-il fiable ?</div><p class="q">AUC : 0,5 = comme le hasard, 1 = parfait.</p><div class="auc" id="auc"></div><ul class="ak" id="c-auc"></ul></div>
</div>
<details class="plus"><summary>Méthode et limites (cliquer pour ouvrir)</summary>
<div class="grille">
<div class="bloc"><b>Les données</b><ul>
<li>Source : Kaggle, « Medical Appointment No Shows Dataset » (publié par marwandiab, issu d'un projet du Nanodegree Data Analysis d'Udacity).</li>
<li>Rendez-vous du système de santé public brésilien, d'après la description du jeu de données.</li>
<li>110 527 rendez-vous (110 521 après nettoyage), 14 colonnes. Une ligne = un rendez-vous : un même patient peut en avoir plusieurs.</li>
<li id="k-pat"></li>
<li>Licence non précisée : utilisé à des fins d'apprentissage et de portfolio.</li></ul>
<b>Ma démarche d'analyse</b><ol>
<li><b>Décrire</b> : taux d'absence par groupe (âge, délai, aide, SMS) avec des requêtes SQL (GROUP BY).</li>
<li><b>Comparer les facteurs</b> : écart entre le groupe le plus et le moins absent.</li>
<li><b>Chercher les biais</b> : un écart peut venir d'un troisième facteur.</li>
<li><b>Comparer à égalité</b> : à âge égal, puis à délai égal.</li>
<li><b>Vérifier avec un modèle</b> : régression logistique (statsmodels) sur 110 482 rendez-vous (samedi exclu, 39 rendez-vous), pour voir quelles variables restent liées aux absences toutes ensemble.</li><li><b>Rester prudente</b> : des liens observés, pas des causes ; groupes trop petits signalés.</li></ol><b>Ce que montre le modèle</b><ul><li>Délai : taux d'absence prédit de 4,2 % le jour même à 34,8 % au-delà de 30 jours, à profil comparable.</li><li>SMS : à délai comparable (rendez-vous à plus de 7 jours), 34,8 % sans SMS contre 30,2 % avec.</li><li>Âge : un peu moins d'absences par tranche de 10 ans de plus (odds ratio 0,91).</li><li>Sexe : pas de lien net. Jour de la semaine : écarts faibles (jeudi et mercredi un peu moins d'absences que le lundi).</li><li>Qualité : AUC de 0,72 (0,72 sur un jeu de test) : le modèle aide à comprendre, il ne prédit pas chaque absence.</li></ul>
<b>Pistes d'action (à tester, pas des résultats)</b><ol>
<li>Cibler les rendez-vous pris plus d'une semaine à l'avance avec un rappel renforcé.</li>
<li>Prévoir une liste d'attente pour remplir les créneaux libérés, comme on cherche un remplaçant quand un poste se libère.</li>
<li>Porter une attention particulière aux 18-34 ans avec un rendez-vous lointain.</li>
<li>Tester l'effet du SMS avec une expérience (SMS envoyé à un échantillon tiré au hasard), car ces données ne permettent pas de trancher.</li></ol></div>
<div class="bloc"><b>Limites</b><ul>
<li>Données brésiliennes de 2016 sur environ 6 semaines : à ne pas transposer telles quelles à un hôpital français.</li>
<li>Liens observés, pas des causes. Avec plus de 110 000 rendez-vous, presque tout est « significatif » : j'ai regardé la taille des effets plutôt que les p-values seules.</li>
<li>Une ligne est un rendez-vous, pas un patient (environ 1,8 rendez-vous par patient) : les rendez-vous d'un même patient ne sont pas indépendants.</li>
<li>Variables mal documentées (aide, absence « True/False », handicap de 0 à 4).</li>
<li>Le modèle ne tient pas compte du quartier ni du motif de consultation (absent) ; on ne sait pas qui reçoit un SMS ni pourquoi.</li></ul>
<b>Pour aller plus loin</b><ul>
<li>Ajouter le quartier au modèle et comparer avec d'autres modèles (arbre de décision, forêt aléatoire).</li>
<li>Mesurer l'effet réel d'un rappel par une expérience (deux groupes tirés au hasard).</li></ul>
<b>Ajouts pour ce tableau de bord</b><ul>
<li>La distribution du délai (boîte à moustaches) et le taux par semaine complètent l'analyse du notebook (section 7).</li></ul>
<table class="d" style="margin-top:10px"><tr><th>Variable</th><th>Définition</th></tr>
<tr><td>Absent</td><td>1 si « No-show » = Yes (hypothèse du projet), 0 sinon</td></tr>
<tr><td>Délai</td><td>Jours entre la prise de rendez-vous et le rendez-vous</td></tr>
<tr><td>Tranches d'âge</td><td>Moins de 18, 18-34, 35-49, 50-64, 65 et +</td></tr>
<tr><td>Tranches de délai</td><td>Même jour, 1-7, 8-30, plus de 30 jours</td></tr>
<tr><td>Aide</td><td>Variable « scholarship » (1 = bénéficie d'une aide), mal documentée</td></tr>
<tr><td>SMS</td><td>Au moins un SMS envoyé au patient</td></tr>
<tr><td>Taux d'absence</td><td>Rendez-vous manqués ÷ rendez-vous du groupe × 100</td></tr></table></div></div>
</details>
</section>
</main>
<footer>Habiba El Bali · Code et notebook : github.com/habibaelbali/missed_appointment · Page générée le __DATE__ par src/dashboard.py</footer>
<div id="tip"></div>
<script>
const D=__DONNEES__;
const BLEU="#9CC4DA",ORANGE="#1D6E91",NS="http://www.w3.org/2000/svg";
const pc=(a,b)=>b?100*a/b:null, f=x=>x==null?"–":x.toFixed(1).replace(".",",")+" %", nf=x=>x.toLocaleString("fr-FR"), c1=x=>x.toFixed(1).replace(".",",");
const tip=document.getElementById("tip"), $=id=>document.getElementById(id);
function el(s,t,a,x){const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);if(x!==undefined)e.textContent=x;s.appendChild(e);return e}
function survol(e,h){e.addEventListener("mousemove",v=>{tip.innerHTML=h;tip.style.display="block";tip.style.left=Math.min(v.clientX+12,innerWidth-230)+"px";tip.style.top=(v.clientY+12)+"px"});e.addEventListener("mouseleave",()=>tip.style.display="none")}
[["f-age",D.ages],["f-delai",D.delais]].forEach(([id,l])=>{$(id).add(new Option("Tous",""));l.forEach(v=>$(id).add(new Option(v,v)))});
$("f-sem").add(new Option("Toutes",""));D.semaines.forEach((s,i)=>$("f-sem").add(new Option("Semaine du "+s,i)));
function filtre(...ig){const F={age:$("f-age").value,delai:$("f-delai").value,aide:$("f-aide").value,sms:$("f-sms").value,sem:$("f-sem").value};
  return D.cube.filter(r=>(ig.includes("age")||!F.age||r.a===F.age)&&(ig.includes("delai")||!F.delai||r.d===F.delai)&&(ig.includes("aide")||F.aide===""||r.h==F.aide)&&(ig.includes("sms")||F.sms===""||r.s==F.sms)&&(ig.includes("sem")||F.sem===""||r.w==F.sem))}
function somme(rows){return rows.reduce((a,r)=>[a[0]+r.n,a[1]+r.x],[0,0])}
function groupe(rows,k,cles,noms){return cles.map((c,i)=>{const [n,x]=somme(rows.filter(r=>r[k]==c));return {nom:noms?noms[i]:c,rdv:n,abs:x,taux:pc(x,n)}})}
function taux(rows){const [n,x]=somme(rows);return pc(x,n)}
function grid(s,m,W,H,mx,y){for(let t=0;t<=mx;t+=10){el(s,"line",{x1:m.l,x2:W-m.r,y1:y(t),y2:y(t),stroke:"#e2e8f0"});el(s,"text",{x:m.l-5,y:y(t)+4,"text-anchor":"end"},t)}}
function barres(id,data,moy,H){H=H||260;const s=$(id);s.innerHTML="";const W=560,m={l:40,r:10,t:18,b:42};
  const mx=Math.max(10,...data.map(d=>d.taux||0),moy||0)*1.18,y=v=>H-m.b-v/mx*(H-m.t-m.b),bw=(W-m.l-m.r)/data.length,top=Math.max(...data.map(d=>d.taux||0));
  grid(s,m,W,H,mx,y);
  data.forEach((d,i)=>{const x=m.l+i*bw+bw*.15,w=bw*.7;if(d.taux==null){el(s,"text",{x:x+w/2,y:y(0)-6,"text-anchor":"middle"},"–")}else{
    const b=el(s,"rect",{x,y:y(d.taux),width:w,height:y(0)-y(d.taux),fill:d.taux===top?ORANGE:BLEU,rx:3,opacity:d.rdv<30?.45:1});
    survol(b,"<b>"+d.nom+"</b><br>Absence : "+f(d.taux)+"<br>"+nf(d.abs)+" manqués sur "+nf(d.rdv));
    el(s,"text",{x:x+w/2,y:y(d.taux)-5,"text-anchor":"middle","font-weight":"bold"},f(d.taux))}
    el(s,"text",{x:x+w/2,y:H-m.b+16,"text-anchor":"middle"},d.nom)});
  if(moy!=null){el(s,"line",{x1:m.l,x2:W-m.r,y1:y(moy),y2:y(moy),stroke:"#475569","stroke-dasharray":"4 3"})}}
function grille(){const s=$("g-grille");s.innerHTML="";const ml=95,mt=26,cw=(560-ml-8)/D.delais.length,ch=36,F=$("f-delai").value;
  s.setAttribute("viewBox","0 0 560 "+(mt+ch*D.ages.length+6));const rr=filtre("age","delai");
  const val=D.ages.map(a=>D.delais.map(d=>{const [n,x]=somme(rr.filter(r=>r.a===a&&r.d===d));return {n,t:pc(x,n)}}));
  const mx=Math.max(1,...val.flat().map(v=>v.t||0));
  D.delais.forEach((d,j)=>el(s,"text",{x:ml+j*cw+cw/2,y:16,"text-anchor":"middle"},d));
  D.ages.forEach((a,i)=>{el(s,"text",{x:ml-8,y:mt+i*ch+ch/2+4,"text-anchor":"end"},a);
    D.delais.forEach((d,j)=>{const v=val[i][j],ok=v.n>=30&&v.t!=null,o=ok?.1+.9*v.t/mx:0;
      const r=el(s,"rect",{x:ml+j*cw+2,y:mt+i*ch+2,width:cw-4,height:ch-4,rx:4,fill:ok?"rgba(29,110,145,"+o+")":"#e2e8f0",stroke:(a===$("f-age").value||d===F)?"#1F2937":"none"});
      survol(r,"<b>"+a+" · "+d+"</b><br>Absence : "+f(v.t)+"<br>"+nf(v.n)+" rendez-vous");
      el(s,"text",{x:ml+j*cw+cw/2,y:mt+i*ch+ch/2+4,"text-anchor":"middle","font-weight":"bold",style:"fill:"+(ok&&o>.6?"#fff":"#334155")},ok?c1(v.t):"–")})})}
function paires(id,rowsOf,noms){const s=$(id);s.innerHTML="";const W=560,H=240,m={l:40,r:10,t:18,b:42};
  const g=D.delais.map(d=>({d,A:rowsOf(d,0),B:rowsOf(d,1)}));
  const mx=Math.max(10,...g.flatMap(x=>[x.A.t||0,x.B.t||0]))*1.18,y=v=>H-m.b-v/mx*(H-m.t-m.b),bw=(W-m.l-m.r)/g.length;
  grid(s,m,W,H,mx,y);
  g.forEach((x,i)=>{[[x.A,BLEU,noms[0]],[x.B,ORANGE,noms[1]]].forEach(([v,c,nom],j)=>{if(v.n<30||v.t==null)return;const w=bw*.36,px=m.l+i*bw+bw*.12+j*w;
    const b=el(s,"rect",{x:px,y:y(v.t),width:w,height:y(0)-y(v.t),fill:c,rx:3});survol(b,"<b>"+x.d+" · "+nom+"</b><br>"+f(v.t)+"<br>"+nf(v.n)+" rendez-vous");
    el(s,"text",{x:px+w/2,y:y(v.t)-4,"text-anchor":"middle"},c1(v.t))});
    el(s,"text",{x:m.l+i*bw+bw/2,y:H-m.b+16,"text-anchor":"middle"},x.d)});return g}
function sms(){const rows=filtre("sms");
  const g=paires("g-sms",(d,k)=>{const [n,x]=somme(rows.filter(r=>r.d===d&&r.s===k));return {n,t:pc(x,n)}},["Pas de SMS","SMS reçu"]);
  const t=(d,k)=>g.find(z=>z.d===d)[k?"B":"A"].t, ok=d=>{const z=g.find(z=>z.d===d);return z.A.n>=30&&z.B.n>=30};
  $("n-sms").textContent=ok("8-30 jours")&&ok("Plus de 30 jours")?"À délai égal, 8-30 jours : "+f(t("8-30 jours",1))+" avec SMS contre "+f(t("8-30 jours",0))+" sans. Plus de 30 jours : "+f(t("Plus de 30 jours",1))+" contre "+f(t("Plus de 30 jours",0))+". Lien observé, pas une preuve que le SMS agit.":"Pas assez de rendez-vous avec et sans SMS dans cette sélection pour comparer."}
function part(){const rows=filtre("delai"),[N,X]=somme(rows);
  const g=paires("g-part",(d,k)=>{const [n,x]=somme(rows.filter(r=>r.d===d));return k?{n,t:pc(x,X)}:{n,t:pc(n,N)}},["Part des rendez-vous","Part des absences"]);
  const z=g.map(x=>({d:x.d,p:x.A.t,a:x.B.t})).filter(x=>x.p!=null&&x.a!=null);const top=z.slice().sort((u,v)=>(v.a-v.p)-(u.a-u.p))[0];
  $("n-part").textContent=top?"« "+top.d+" » représente "+f(top.p)+" des rendez-vous mais "+f(top.a)+" des absences.":"–"}
function tendance(){const s=document.createElementNS(NS,"svg");const rows=filtre("sem"),W=760,H=330,m={l:40,r:10,t:18,b:42};
  const g=D.semaines.map((lab,i)=>{const [n,x]=somme(rows.filter(r=>r.w===i));return {nom:lab,n,x,t:pc(x,n)}});
  const mx=Math.max(10,...g.map(d=>d.t||0))*1.25,y=v=>H-m.b-v/mx*(H-m.t-m.b),bw=(W-m.l-m.r)/g.length,nmax=Math.max(1,...g.map(d=>d.n));
  grid(s,m,W,H,mx,y);
  g.forEach((d,i)=>{const h=d.n/nmax*(H-m.t-m.b)*.35,x=m.l+i*bw+bw*.25,b=el(s,"rect",{x,y:H-m.b-h,width:bw*.5,height:h,fill:"#dbe2ea",rx:2});
    survol(b,"<b>Semaine du "+d.nom+"</b><br>"+nf(d.n)+" rendez-vous<br>"+f(d.t));if(i%2===0)el(s,"text",{x:m.l+i*bw+bw/2,y:H-m.b+16,"text-anchor":"middle"},d.nom)});
  const pts=g.map((d,i)=>d.t==null?null:[m.l+i*bw+bw/2,y(d.t),d]).filter(Boolean);
  if(pts.length>1)el(s,"polyline",{points:pts.map(p=>p[0]+","+p[1]).join(" "),fill:"none",stroke:ORANGE,"stroke-width":2.5});
  pts.forEach(([px,py,d])=>{const c=el(s,"circle",{cx:px,cy:py,r:5,fill:d.n<30?"#fff":ORANGE,stroke:ORANGE,"stroke-width":2});
    survol(c,"<b>Semaine du "+d.nom+"</b><br>Absence : "+f(d.t)+"<br>"+nf(d.n)+" rendez-vous");el(s,"text",{x:px,y:py-9,"text-anchor":"middle","font-weight":"bold"},c1(d.t))});
  const v=g.filter(d=>d.t!=null&&d.n>=30);$("n-tend").textContent=v.length>1?"le taux d'absence varie d'une semaine à l'autre, entre "+f(Math.min(...v.map(d=>d.t)))+" et "+f(Math.max(...v.map(d=>d.t)))+" (semaines de 30 rendez-vous ou plus).":"Pas assez de semaines pour voir une tendance."}
function boite(){const s=$("g-box");s.innerHTML="";const B=D.box[$("f-age").value||"Tous âges"],W=560,H=260,m={l:46,r:10,t:18,b:42};
  const arr=[["Présents",B.present,BLEU],["Absents",B.absent,ORANGE]];const mx=Math.max(10,...arr.map(a=>a[1]?a[1].p95:0))*1.1,y=v=>H-m.b-v/mx*(H-m.t-m.b);
  for(let t=0;t<=mx;t+=Math.ceil(mx/5/5)*5){el(s,"line",{x1:m.l,x2:W-m.r,y1:y(t),y2:y(t),stroke:"#e2e8f0"});el(s,"text",{x:m.l-5,y:y(t)+4,"text-anchor":"end"},t)}
  el(s,"text",{x:12,y:H/2,transform:"rotate(-90 12 "+H/2+")","text-anchor":"middle"},"Délai (jours)");
  arr.forEach(([nom,st,c],i)=>{const cx=m.l+(i+.5)*(W-m.l-m.r)/2,w=70;el(s,"text",{x:cx,y:H-m.b+16,"text-anchor":"middle"},nom);if(!st)return;
    const g=el(s,"g",{});el(s,"line",{x1:cx,x2:cx,y1:y(st.p5),y2:y(st.p95),stroke:"#475569"});
    const r=el(s,"rect",{x:cx-w/2,y:y(st.q3),width:w,height:Math.max(1,y(st.q1)-y(st.q3)),fill:c,opacity:.85,rx:3});
    el(s,"line",{x1:cx-w/2,x2:cx+w/2,y1:y(st.med),y2:y(st.med),stroke:"#1F2937","stroke-width":2.5});
    el(s,"circle",{cx,cy:y(st.moy),r:4,fill:"#fff",stroke:"#1F2937"});
    [st.p5,st.p95].forEach(v=>el(s,"line",{x1:cx-12,x2:cx+12,y1:y(v),y2:y(v),stroke:"#475569"}));
    survol(r,"<b>"+nom+"</b> ("+nf(st.n)+" rdv)<br>Médiane : "+c1(st.med)+" j · moyenne : "+c1(st.moy)+" j<br>50 % centraux : "+c1(st.q1)+" à "+c1(st.q3)+" j<br>5 % à 95 % : "+c1(st.p5)+" à "+c1(st.p95)+" j")});
  $("c-box").innerHTML=B.present&&B.absent?"<li><b>"+(B.absent.med>B.present.med?"Oui.":"Pas ici.")+"</b> Délai médian : "+c1(B.absent.med)+" jours pour les absents contre "+c1(B.present.med)+" pour les présents.</li><li>Moyenne : "+c1(B.absent.moy)+" contre "+c1(B.present.moy)+" jours.</li>"+(B.absent.med>B.present.med?"<li>La boîte des absents est décalée vers la droite : ils avaient pris rendez-vous plus tôt.</li>":""):"<li>–</li>";$("n-box").textContent=B.present&&B.absent?"Délai médian : "+c1(B.absent.med)+" jours pour les absents contre "+c1(B.present.med)+" pour les présents.":"–"}
function maj(){const rows=filtre(),[n,x]=somme(rows),tg=taux(D.cube);
  $("k-abs").textContent=nf(x);$("k-abs2").textContent="sur "+nf(n)+" rendez-vous";
  $("k-taux").textContent=f(pc(x,n));
  const e=n?pc(x,n)-tg:null;$("k-sur").textContent=n?"soit 1 rendez-vous sur "+Math.round(n/Math.max(x,1))+(e!=null&&Math.abs(e)>=.05?" · "+(e>=0?"+":"−")+c1(Math.abs(e))+" pt vs moyenne ("+f(tg)+")":""):"–";$("k-pat").textContent=nf(D.patients)+" patients distincts après nettoyage (un patient peut avoir plusieurs rendez-vous).";
  const dl=groupe(filtre("delai"),"d",D.delais),ag=groupe(filtre("age"),"a",D.ages),ai=groupe(filtre("aide"),"h",[1,0],["Avec aide","Sans aide"]);
  barres("g-delai",dl,taux(filtre("delai")));barres("g-age",ag,taux(filtre("age")));barres("g-aide",ai,taux(filtre("aide")));
  const dd=dl.filter(z=>z.taux!=null&&z.rdv>=30),mn=Math.min(...dd.map(z=>z.taux)),mxd=Math.max(...dd.map(z=>z.taux));
  const zh=dd.length?dd.reduce((u,v)=>v.taux>u.taux?v:u):null,zb=dd.length?dd.reduce((u,v)=>v.taux<u.taux?v:u):null;
  $("k-haut").textContent=zh?zh.nom:"–";$("k-haut2").textContent=zh?f(zh.taux)+" de rendez-vous manqués":"Pas assez de rendez-vous";$("k-bas").textContent=zb?zb.nom:"–";$("k-bas2").textContent=zb?f(zb.taux)+" de rendez-vous manqués":"Pas assez de rendez-vous";
  $("n-delai").textContent=dd.length>1?"Écart entre le délai le plus bas ("+f(mn)+") et le plus haut ("+f(mxd)+").":"Choisis « Tous » pour le délai afin de comparer.";
  const g=ag.filter(z=>z.taux!=null&&z.rdv>=30);$("n-age").textContent=g.length>1?"Écart entre la tranche la plus basse ("+f(Math.min(...g.map(z=>z.taux)))+") et la plus haute ("+f(Math.max(...g.map(z=>z.taux)))+").":"Choisis « Tous » pour l'âge afin de comparer.";
  const aa=ai.filter(z=>z.taux!=null&&z.rdv>=30);$("n-aide").textContent=aa.length==2?"Avec aide : "+f(aa[0].taux)+" · sans aide : "+f(aa[1].taux)+". Plus petit que l'écart du délai, mais bien présent : la variable reste dans le modèle.":"Choisis « Tous » pour l'aide afin de comparer.";
  const L=(id,a)=>{$(id).innerHTML=a.map(t=>"<li>"+t+"</li>").join("")};
  L("c1",n?["<b>Plus l'attente est longue, plus il y a d'absences.</b> Le délai d'attente est le facteur le plus lié aux absences (voir les graphiques ci-dessous)."]:["Aucun rendez-vous dans cette sélection."]);
  tendance();grille();boite();sms();part();$("c1").innerHTML+="<li><b>Dans le temps :</b> "+$("n-tend").textContent+"</li>"}
(function(){const all=D.cube,tg=taux(all),dl=groupe(all,"d",D.delais),ag=groupe(all,"a",D.ages),ai=groupe(all,"h",[1,0]),
  amp=a=>Math.max(...a.map(z=>z.taux))-Math.min(...a.map(z=>z.taux)),aH=ag.reduce((u,v)=>v.taux>u.taux?v:u),aB=ag.reduce((u,v)=>v.taux<u.taux?v:u),
  g=(d,k)=>taux(all.filter(r=>r.d===d&&r.s===k)),sb=taux(all.filter(r=>r.s===0)),sa=taux(all.filter(r=>r.s===1)),
  dif=d=>(g(d,1)-g(d,0)>=0?"+":"−")+c1(Math.abs(g(d,1)-g(d,0))),
  jeune=r=>["Moins de 18","18-34","35-49"].includes(r.a),
  ok50=D.delais.filter(d=>d!=="Même jour").every(d=>taux(all.filter(r=>r.d===d&&jeune(r)))>taux(all.filter(r=>r.d===d&&!jeune(r)))),
  dernier=D.delais[D.delais.length-1],premier=D.delais[0],
  tousAges=D.ages.every(a=>taux(all.filter(r=>r.a===a&&r.d===dernier))>taux(all.filter(r=>r.a===a&&r.d===premier)));
  const EF=D.modele.effets,CAP={"delai Plus de 30 jours":["Délai d'attente","plus de 30 jours, contre un rendez-vous le jour même"],"aide":["Aide sociale","avec aide, contre sans aide"],"sms":["SMS de rappel","SMS reçu, rendez-vous à plus de 7 jours"],"age_10ans":["Âge","10 ans de plus"]};
  const LG=Object.keys(CAP).map(k=>{const r=EF.find(z=>z.cle===k);return r?{k,pts:r.pts,nom:CAP[k][0],sous:CAP[k][1]}:null}).filter(Boolean).sort((u,v)=>Math.abs(v.pts)-Math.abs(u.pts));
  const mxg=Math.max(1,...LG.map(g=>Math.abs(g.pts)));
  LG.forEach((g,i)=>{const e=document.createElement("div");e.className="frow"+(i===0?" top":"");const w=Math.max(2,50*Math.abs(g.pts)/mxg),pos=g.pts>=0,col=pos?ORANGE:"#2BA9A0";
    e.innerHTML="<div class='fn'><b>"+g.nom+"</b><span>"+g.sous+"</span></div><div class='fb'><u></u><i style='width:"+w+"%;"+(pos?"left:50%":"right:50%")+";background:"+col+"'></i></div><div class='fv' style='color:"+(pos?"#0F4C69":"#0B7A70")+"'>"+(pos?"+":"−")+c1(Math.abs(g.pts))+" pt"+(Math.abs(g.pts)>=1.95?"s":"")+"</div>";$("faits").appendChild(e)});
  const LL=(id,a)=>{$(id).innerHTML=a.map(t=>"<li>"+t+"</li>").join("")},
  sh=(r,k)=>nf(somme(r)[k]),
  tp=D.delais.length-1,
  SA=somme(all),zs=dl.map(z=>({nom:z.nom,pR:100*z.rdv/SA[0],pA:100*z.abs/SA[1]})),zt=zs.reduce((u,v)=>(v.pA-v.pR>u.pA-u.pR)?v:u),pA=zt.pA,pR=zt.pR;
  LL("c-delai",["<b>"+(dl[3].taux>dl[0].taux+2?"Oui.":"Écart faible.")+"</b> "+f(dl[0].taux)+" d'absence le jour même contre "+f(dl[3].taux)+" au-delà de 30 jours ("+c1(amp(dl))+" points).","Lien observé, pas une cause démontrée.","Hypothèse : un rendez-vous pris pour le jour même répond à un besoin pressant ; un rendez-vous lointain est plus facile à oublier. Le motif de consultation n'est pas dans les données : je ne peux pas le vérifier."]);
  LL("c-age",["<b>Un peu.</b> "+aH.nom+" : "+f(aH.taux)+" ; "+aB.nom+" : "+f(aB.taux)+" ("+c1(amp(ag))+" points).","L'écart est plus faible que celui du délai.","Les données ne disent pas pourquoi : disponibilité et type de consultation peuvent jouer."]);
  LL("c-grille",[tousAges?"<b>Le délai.</b> Il est associé à plus d'absences dans toutes les tranches d'âge : ce n'est pas seulement un effet de l'âge.":"<b>Le délai</b> joue dans la plupart des tranches d'âge.",ok50?"Hors jour même, les moins de 50 ans s'absentent davantage que les 50 ans et plus.":"",
   "Je n'ai croisé que deux facteurs : d'autres (quartier, motif de consultation) peuvent jouer."].filter(Boolean));
  LL("c-sms",["<b>Pas démontré.</b> En brut : "+f(sa)+" d'absence avec SMS contre "+f(sb)+" sans"+(sa>sb?" (trompeur : les SMS partent surtout pour les rendez-vous lointains)":"")+".","À délai égal : "+dif("1-7 jours")+" (1-7 j), "+dif("8-30 jours")+" (8-30 j), "+dif("Plus de 30 jours")+" (plus de 30 j) points.","Je ne sais pas qui reçoit un SMS ni selon quels critères : ces données ne permettent pas de trancher."]);
  LL("c-aide",["<b>Écart "+(Math.abs(ai[0].taux-ai[1].taux)<2?"faible":(Math.abs(ai[0].taux-ai[1].taux)<8?"modéré":"net"))+".</b> Avec aide : "+f(ai[0].taux)+" ; sans aide : "+f(ai[1].taux)+" ("+c1(Math.abs(ai[0].taux-ai[1].taux))+" points).","Les patients avec aide sont plus jeunes et ont des délais un peu plus courts.","La variable est mal documentée : à interpréter avec prudence."]);
  LL("c-part",["<b>"+zt.nom+" :</b> "+pR.toFixed(1).replace(".",",")+" % des rendez-vous mais "+pA.toFixed(1).replace(".",",")+" % des absences : c'est le délai le plus sur-représenté dans les absences.","Quand la part des absences dépasse celle des rendez-vous, ce délai pèse plus que son poids dans l'activité."]);
})();
function modele(){const M=D.modele,c2=x=>x.toFixed(2).replace(".",","),vert="#2BA9A0",gris="#94a3b8";
  const s=$("g-forest");s.innerHTML="";const rows=M.effets,h=27,top=12,xz=360,
    mxp=Math.max(10,...rows.map(r=>Math.abs(r.pts)))*1.15,sc=v=>v/mxp*215,fin=top+h*rows.length,sg=v=>(v>=0?"+":"−")+c1(Math.abs(v))+" pt";
  s.setAttribute("viewBox","0 0 640 "+(fin+34));
  el(s,"line",{x1:xz,x2:xz,y1:4,y2:fin,stroke:"#475569","stroke-width":1.5});
  rows.forEach((r,i)=>{const y=top+h*i+h/2,c=Math.abs(r.pts)<.5?gris:(r.pts>0?ORANGE:vert),w=Math.max(Math.abs(sc(r.pts)),1.5);
    el(s,"text",{x:0,y:y+4,style:"font-weight:600"},r.nom);
    const b=el(s,"rect",{x:r.pts>=0?xz:xz-w,y:y-8,width:w,height:16,fill:c,rx:3});
    el(s,"text",{x:r.pts>=0?xz+w+5:xz-w-5,y:y+4,"text-anchor":r.pts>=0?"start":"end",style:"font-weight:700"},sg(r.pts));
    const hit=el(s,"rect",{x:0,y:y-h/2,width:640,height:h,fill:"transparent"});
    survol(hit,"<b>"+r.nom+"</b><br>"+(r.pts>=0?"+":"−")+c1(Math.abs(r.pts))+" points de taux d'absence")});
  el(s,"text",{x:xz-8,y:fin+22,"text-anchor":"end",style:"fill:#2BA9A0"},"← moins d'absences");el(s,"text",{x:xz+8,y:fin+22,style:"fill:#0F4C69"},"plus d'absences →");
  const g=k=>M.effets.find(r=>r.cle===k),d3=g("delai Plus de 30 jours"),sm=g("sms"),ag=g("age_10ans");
  $("c-forest").innerHTML=["<b>Le délai pèse le plus :</b> rendez-vous à plus de 30 jours, "+(d3?sg(d3.pts):"")+" d'absence par rapport à un rendez-vous le jour même, à profil comparable.",
    sm?"<b>Le SMS</b> est associé à "+c1(Math.abs(sm.pts))+" points d'absence en moins pour les rendez-vous à plus de 7 jours.":"",
    ag?"<b>L'âge</b> : "+c1(Math.abs(ag.pts))+" points d'absence en moins pour 10 ans de plus.":"",
    (g("aide")&&g("alcool"))?"<b>Aide sociale</b> ("+sg(g("aide").pts)+") et <b>alcoolisme</b> ("+sg(g("alcool").pts)+") sont aussi liés à plus d'absences. Ils comptent dans le modèle, mais l'alcoolisme concerne peu de rendez-vous"+(M.prev.alcool!=null?" ("+c1(M.prev.alcool)+" %)":"")+" : son poids sur le total reste limité.":"",
    "Le sexe et le jour de la semaine ont peu d'effet. Ce sont des associations, pas des causes."].filter(Boolean).map(t=>"<li>"+t+"</li>").join("");
  const s2=$("g-pred");s2.innerHTML="";const W=560,H2=240,m={l:40,r:10,t:18,b:42},mx=Math.max(10,...M.brut,...M.pred)*1.18,y=v=>H2-m.b-v/mx*(H2-m.t-m.b),bw=(W-m.l-m.r)/D.delais.length;
  grid(s2,m,W,H2,mx,y);
  D.delais.forEach((d,i)=>{[[M.brut[i],BLEU,"Observé"],[M.pred[i],ORANGE,"Prédit par le modèle"]].forEach(([v,c,nom],j)=>{const w=bw*.36,x=m.l+i*bw+bw*.12+j*w;
    const b=el(s2,"rect",{x,y:y(v),width:w,height:y(0)-y(v),fill:c,rx:3});survol(b,"<b>"+d+" · "+nom+"</b><br>"+f(v));
    el(s2,"text",{x:x+w/2,y:y(v)-4,"text-anchor":"middle",style:"font-size:11px;font-weight:700"},c1(v))});
    el(s2,"text",{x:m.l+i*bw+bw/2,y:H2-m.b+16,"text-anchor":"middle"},d)});
  $("c-pred").innerHTML=["À profil comparable, le taux d'absence prédit passe de <b>"+f(M.pred[0])+"</b> le jour même à <b>"+f(M.pred[3])+"</b> au-delà de 30 jours.",
    Math.max(...M.brut.map((v,i)=>Math.abs(v-M.pred[i])))<3?"Les taux prédits sont proches des taux observés : le délai reste très lié aux absences quand l'âge, le SMS et les autres variables sont pris en compte.":"Les taux prédits diffèrent des taux observés : une partie de l'écart du délai vient des autres variables (âge, SMS…).",
    "<b>SMS</b> : pour les rendez-vous à plus de 7 jours, "+f(M.sms_sans)+" d'absences prédites sans SMS contre "+f(M.sms_avec)+" avec SMS. Une association à tester, pas une preuve."].map(t=>"<li>"+t+"</li>").join("");
  $("auc").innerHTML="<div class='gros'>"+c2(M.auc)+"</div><div class='gt'>"+(Math.abs(M.auc-M.auc_test)<.02?"Sur un jeu de test : <b>"+c2(M.auc_test)+"</b>. Valeur proche : le modèle n'est pas « appris par cœur ». ":"Sur un jeu de test : <b>"+c2(M.auc_test)+"</b>. Valeur différente : le modèle est peut-être trop ajusté à ces données. ")+"Correct mais modeste : il aide à comprendre, il ne prédit pas chaque absence.</div>";
  $("c-auc").innerHTML="";}
document.querySelectorAll("#onglets button").forEach(b=>b.onclick=()=>{document.querySelectorAll("#onglets button").forEach(x=>x.classList.toggle("on",x===b));
  document.querySelectorAll(".onglet").forEach(s=>s.classList.toggle("on",s.id==="t-"+b.dataset.t));document.querySelector(".filtres").style.display=b.dataset.t==="me"?"none":""});
$("csv").onclick=()=>{const l=["tranche_age;tranche_delai;aide;sms;semaine;rendez_vous;absents"].concat(D.cube.map(r=>[r.a,r.d,r.h,r.s,D.semaines[r.w],r.n,r.x].join(";")));
  const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([l.join("\n")],{type:"text/csv"}));a.download="absences_agregees.csv";a.click()};
["f-age","f-delai","f-aide","f-sms","f-sem"].forEach(i=>$(i).onchange=maj);
$("reset").onclick=()=>{["f-age","f-delai","f-aide","f-sms","f-sem"].forEach(i=>$(i).value="");maj()};
modele();
maj();
</script></html>"""

page = (MODELE.replace("__DONNEES__", json.dumps(DONNEES, ensure_ascii=False))
        .replace("__PERIODE__", "Rendez-vous du " + DONNEES["periode"])
        .replace("__DATE__", date.today().strftime("%d/%m/%Y")))
SORTIE.parent.mkdir(exist_ok=True)
SORTIE.write_text(page, encoding="utf-8")
print("Page écrite :", SORTIE)
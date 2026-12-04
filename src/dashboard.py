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

DONNEES = {
    "ages": [str(a) for a in df["tranche_age"].cat.categories],
    "delais": [str(d) for d in df["tranche_delai"].cat.categories],
    "semaines": [pd.Timestamp(s).strftime("%d/%m") for s in semaines],
    "patients": int(df["PatientId"].nunique()),
    "periode": f'{df["date_rdv"].min():%d/%m/%Y} au {df["date_rdv"].max():%d/%m/%Y}',
    "cube": CUBE, "box": BOX,
}

MODELE = r"""<!doctype html><html lang="fr"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rendez-vous médicaux manqués · Tableau de bord</title>
<style>
*{box-sizing:border-box} body{margin:0;font-family:system-ui,-apple-system,sans-serif;background:#eef2f6;color:#0f172a}
header{background:linear-gradient(120deg,#0b3b4a,#0f172a);color:#fff;padding:20px 24px}
.in{max-width:1220px;margin:0 auto} header h1{margin:0;font-size:1.4rem}
header p{margin:6px 0 0;color:#a5b4c3;font-size:.88rem}
.tags span{display:inline-block;background:#ffffff1c;border-radius:20px;padding:2px 10px;font-size:.75rem;margin:8px 6px 0 0;color:#e2e8f0}
.bar{position:sticky;top:0;z-index:6;background:#fff;box-shadow:0 1px 4px #0002}
.onglets{display:flex;gap:2px;overflow-x:auto;border-bottom:1px solid #e2e8f0}
.onglets button{background:none;border:0;border-bottom:3px solid transparent;padding:12px 16px;font-size:.9rem;color:#475569;cursor:pointer;white-space:nowrap}
.onglets button.on{color:#0b3b4a;border-bottom-color:#F58518;font-weight:600}
.filtres{display:flex;gap:10px;flex-wrap:wrap;align-items:end;padding:10px 0}
.filtres label{font-size:.68rem;color:#64748b;display:flex;flex-direction:column;gap:3px;text-transform:uppercase;letter-spacing:.04em}
.filtres select,.filtres input{padding:6px;border-radius:6px;border:1px solid #cbd5e1;font-size:.85rem;min-width:130px;background:#fff}
.btn{padding:7px 12px;border-radius:6px;border:0;background:#0b3b4a;color:#fff;cursor:pointer;font-size:.82rem}
.btn.l{background:#fff;color:#0b3b4a;border:1px solid #cbd5e1}
main{max-width:1220px;margin:0 auto;padding:16px}
.onglet{display:none} .onglet.on{display:block}
.desc{background:#fff;border-left:4px solid #0b3b4a;border-radius:6px;padding:10px 14px;margin:0 0 14px;font-size:.9rem;box-shadow:0 1px 2px #0001}
.desc b{color:#0b3b4a}
.synth{background:#fff;border-radius:10px;padding:14px 20px;box-shadow:0 1px 2px #0001;border-left:5px solid #F58518;margin-bottom:14px}
.synth ol{margin:6px 0 0 18px;padding:0;line-height:1.7}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin-bottom:14px}
.kpi{background:#fff;border-radius:10px;padding:14px 16px;box-shadow:0 1px 2px #0001;border-top:4px solid #9DB4CE}
.kpi.o{border-top-color:#F58518} .kpi small{color:#64748b;font-size:.7rem;text-transform:uppercase;letter-spacing:.04em}
.kpi{position:relative}
.kpi i{position:absolute;top:10px;right:12px;width:18px;height:18px;border-radius:50%;background:#e2e8f0;color:#475569;font:700 .7rem/18px sans-serif;text-align:center;cursor:help}
.kpi em{display:none;position:absolute;z-index:6;top:34px;left:6px;right:6px;background:#0b3b4a;color:#fff;font-style:normal;font-size:.76rem;line-height:1.4;padding:9px 11px;border-radius:8px;box-shadow:0 6px 18px #0003}
.kpi i:hover+em,.kpi i:focus+em{display:block}
.faits{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin-bottom:14px}
.fait{background:#fff;border-radius:10px;padding:14px 16px;box-shadow:0 1px 2px #0001;border-left:5px solid #F58518}
.fait small{color:#64748b;font-size:.7rem;text-transform:uppercase;letter-spacing:.04em}
.fait small{display:block;margin-bottom:6px;min-height:2.3em}
.fait .vd{margin:0;display:inline-block;color:#fff}
.fait b{display:block;font-size:1.3rem;margin:4px 0 2px;color:#0b3b4a;line-height:1.15}
.fait span{font-size:.82rem;color:#334155;line-height:1.35;display:block}
.enjeu{background:#fff;border-left:5px solid #0b3b4a;border-radius:6px;padding:10px 14px;margin:0 0 14px;font-size:.92rem;box-shadow:0 1px 2px #0001}
.bandeau{background:#0b3b4a;color:#fff;font-weight:700;font-size:.95rem;padding:8px 14px;border-radius:6px;margin:6px 0 10px}
.bloc2{display:grid;grid-template-columns:minmax(0,1fr) 290px;gap:14px;margin-bottom:14px;align-items:start}
.bloc2>.carte{margin:0}
.cote{background:#fff;border-radius:10px;padding:14px 16px;box-shadow:0 1px 2px #0001;border-left:5px solid #2aa5b3}
.cote h4{margin:0 0 6px;font-size:.92rem;color:#0b3b4a;text-decoration:underline;text-decoration-color:#2aa5b3;text-underline-offset:3px}
.cote ul{margin:0;padding-left:16px;font-size:.84rem;line-height:1.5}.cote li{margin-bottom:6px}
.bloc2 .kpis{grid-template-columns:repeat(5,1fr);gap:8px}.bloc2 .kpi{padding:12px 10px}.bloc2 .kpi b{font-size:1.45rem}.bloc2 .kpi i{right:6px;top:6px}
.bloc2 .faits{grid-template-columns:repeat(3,1fr)}
.bloc2 .grille.trois{grid-template-columns:repeat(3,minmax(0,1fr))}.bloc2 .grille.trois .carte{padding:10px}
.bloc2 .kpi small{display:block;padding-right:14px;font-size:.64rem}
@media(max-width:900px){.bloc2 .kpis,.bloc2 .faits{grid-template-columns:repeat(2,1fr)}.bloc2{grid-template-columns:1fr}}
.qr{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px;margin:10px 0 14px}
.qa{background:#f8fafc;border-radius:8px;padding:10px 12px;border-left:4px solid #9DB4CE}
.qa h4{margin:0 0 4px;font-size:.88rem;color:#0b3b4a}
.qa p{margin:0;font-size:.84rem;line-height:1.45}
.vd{display:inline-block;font-size:.7rem;font-weight:700;padding:1px 8px;border-radius:10px;margin-right:6px;color:#fff;background:#0b3b4a;vertical-align:1px}
.vd.n{background:#64748b} .vd.p{background:#F58518}
.concl{background:#fff;border-radius:10px;padding:16px 20px;box-shadow:0 1px 2px #0001;border-top:4px solid #0b3b4a;margin-bottom:14px}
.concl h3{margin:0;font-size:1.05rem}
.fin{background:#0b3b4a;color:#fff;border-radius:8px;padding:12px 16px;font-size:.92rem;line-height:1.5}
.concl .act{margin:10px 0 0;padding-left:18px;font-size:.86rem;line-height:1.6}
details.plus{background:#fff;border-radius:10px;padding:10px 16px;box-shadow:0 1px 2px #0001;margin-bottom:14px;font-size:.88rem}
details.plus summary{cursor:pointer;font-weight:600;color:#0b3b4a}
details.plus p{margin:8px 0 0;line-height:1.55}
.kpi b{display:block;font-size:1.8rem;margin-top:2px} .kpi span{font-size:.76rem;color:#64748b}
.grille{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:14px;margin-bottom:14px}
.trois{grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}
.carte{background:#fff;border-radius:10px;padding:14px 16px;box-shadow:0 1px 2px #0001}
.carte h3{margin:0;font-size:.98rem} .carte .q{margin:2px 0 8px;font-size:.78rem;color:#64748b}
.carte .note{margin:8px 0 0;font-size:.8rem;background:#fff7ed;border-radius:6px;padding:6px 10px}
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
#tip{position:fixed;pointer-events:none;background:#0f172a;color:#fff;padding:6px 10px;border-radius:6px;font-size:12px;display:none;z-index:9}
@media print{.bar{position:static}.onglets,.btn{display:none}.onglet{display:block!important}body{background:#fff}}
</style>
<header><div class="in"><h1>Rendez-vous médicaux manqués : qui s'absente, et dans quelles conditions ?</h1>
<p>Tableau de bord d'analyse de données de santé · Habiba El Bali</p>
<div class="tags"><span>__PERIODE__</span></div></div></header>

<div class="bar"><div class="in" style="padding:0 16px">
<div class="onglets" id="onglets">
<button data-t="ov" class="on">Vue d'ensemble</button><button data-t="da">Délai et âge</button>
<button data-t="sa">SMS et aide</button><button data-t="de">Détail</button><button data-t="me">Méthode et limites</button></div>
<div class="filtres">
<label>Tranche d'âge<select id="f-age"></select></label>
<label>Délai d'attente<select id="f-delai"></select></label>
<label>Aide<select id="f-aide"><option value="">Tous</option><option value="1">Avec aide</option><option value="0">Sans aide</option></select></label>
<label>SMS de rappel<select id="f-sms"><option value="">Tous</option><option value="1">SMS reçu</option><option value="0">Pas de SMS</option></select></label>
<label>Semaine du rendez-vous<select id="f-sem"></select></label>
<button class="btn" id="reset">Réinitialiser</button><button class="btn l" id="csv">Exporter (CSV)</button></div></div></div>

<main>
<section class="onglet on" id="t-ov">
<div class="enjeu"><b>Enjeu :</b> un rendez-vous manqué est un créneau perdu pour le patient, pour l'équipe soignante et pour ceux qui attendaient une place. <b>Comprendre qui s'absente et dans quelles conditions</b> pour proposer des solutions simples.</div>
<div class="bandeau">1 · Quelle est l'ampleur du problème ?</div>
<div class="bloc2"><div>
<div class="kpis">
<div class="kpi"><small>Rendez-vous</small><i tabindex="0">i</i><em>Nombre de rendez-vous pris dans la période, après nettoyage. C'est la taille de l'échantillon : plus il est grand, plus les taux sont fiables.</em><b id="k-rdv">–</b><span>dans la sélection</span></div>
<div class="kpi o"><small>Rendez-vous manqués</small><i tabindex="0">i</i><em>Patients qui ne sont pas venus (« No-show » = Oui). Chacun est un créneau perdu pour l'équipe et pour un autre patient.</em><b id="k-abs">–</b><span id="k-abs2">–</span></div>
<div class="kpi o"><small>Taux d'absence</small><i tabindex="0">i</i><em>Rendez-vous manqués ÷ rendez-vous. C'est l'indicateur principal : 20 % veut dire 1 rendez-vous sur 5 non honoré. La comparaison à la moyenne globale dit si la sélection s'absente plus ou moins que d'habitude.</em><b id="k-taux">–</b><span id="k-ecart">–</span></div>
<div class="kpi o"><small>Écart selon le délai</small><i tabindex="0">i</i><em>Différence de taux entre le délai où l'on s'absente le moins (jour même) et celui où l'on s'absente le plus. Plus l'écart est grand, plus le délai est associé aux absences. Lien observé, pas une cause.</em><b id="k-gap">–</b><span>points entre délai le plus bas et le plus haut</span></div>
<div class="kpi"><small>Patients distincts</small><i tabindex="0">i</i><em>Un même patient peut avoir plusieurs rendez-vous : il y a donc moins de patients que de rendez-vous. Ce chiffre ne change pas avec les filtres.</em><b id="k-pat">–</b><span>après nettoyage (tous les rendez-vous)</span></div></div>
<div class="grille trois" style="margin-bottom:0">
<div class="carte"><h3>Présents et absents</h3><p class="q">Part des rendez-vous manqués dans la sélection.</p><svg id="g-d1" viewBox="0 0 400 200"></svg></div>
<div class="carte"><h3>Rappel par SMS</h3><p class="q">Part des rendez-vous avec et sans SMS.</p><svg id="g-d2" viewBox="0 0 400 200"></svg></div>
<div class="carte"><h3>Aide</h3><p class="q">Part des rendez-vous avec et sans aide.</p><svg id="g-d3" viewBox="0 0 400 200"></svg></div></div>
</div>
<aside class="cote"><h4>Ce que ça répond</h4><ul id="c1"></ul></aside></div>
<div class="bandeau">2 · Qu'est-ce qui est lié aux absences ?</div>
<div class="bloc2"><div class="faits" id="faits"></div>
<aside class="cote"><h4>À retenir</h4><ul id="c2"></ul></aside></div>
<div class="bandeau">3 · Le taux change-t-il au fil du temps ?</div>
<div class="bloc2"><div class="carte"><h3>Évolution par semaine de rendez-vous</h3>
<p class="q">Ligne orange = taux d'absence. Barres grises = nombre de rendez-vous. Les premières et dernières semaines sont incomplètes.</p>
<svg id="g-tend" viewBox="0 0 1100 250"></svg><p class="note" id="n-tend" style="display:none"></p></div>

<aside class="cote"><h4>Ce que ça répond</h4><ul id="c3"></ul></aside></div>
<div class="bandeau">4 · Que faire ?</div>
<div class="concl"><h3>Pistes à tester</h3>
<ol class="act"><li>Cibler un rappel renforcé sur les rendez-vous pris plus d'une semaine à l'avance.</li><li>Prévoir une liste d'attente pour remplir les créneaux libérés.</li><li>Tester l'effet du SMS avec une expérience (SMS envoyé à un échantillon tiré au hasard).</li></ol>
<p style="margin:8px 0 0;font-size:.76rem;color:#64748b">Données brésiliennes de 2016, environ 6 semaines : liens observés, pas des causes ; non transposables telles quelles à un hôpital français.</p></div>
<details class="plus"><summary>Pourquoi ce projet ? Comment lire cette page ?</summary>
<p>Dans un hôpital, un rendez-vous manqué est un créneau perdu pour le patient, pour l'équipe soignante et pour ceux qui attendaient une place. Comprendre quand et chez qui les absences sont les plus fréquentes peut aider à mieux gérer les créneaux, comme on cherche à combler vite une absence dans le remplacement de postes que je connais par mon entourage.</p>
<p><b>Lire la page :</b> les filtres du haut recalculent tout. Orange = absences, bleu = volumes. Le petit « i » sur chaque case explique l'indicateur. Passe la souris sur un graphique pour voir les valeurs exactes.</p></details>
</section>

<section class="onglet" id="t-da">
<div class="bandeau">1 · Le temps d'attente change-t-il les absences ?</div>
<div class="bloc2"><div class="carte"><p class="q">Chaque barre = un délai entre la prise de rendez-vous et la consultation. Plus haut = plus d'absences.</p><svg id="g-delai" viewBox="0 0 560 260"></svg><p class="note" id="n-delai"></p></div>
<aside class="cote"><h4>Ce que ça répond</h4><ul id="c-delai"></ul></aside></div>
<div class="bandeau">2 · L'âge change-t-il les absences ?</div>
<div class="bloc2"><div class="carte"><p class="q">Chaque barre = une tranche d'âge. Pointillés = taux moyen de la sélection.</p><svg id="g-age" viewBox="0 0 560 260"></svg><p class="note" id="n-age"></p></div>
<aside class="cote"><h4>Ce que ça répond</h4><ul id="c-age"></ul></aside></div>
<div class="bandeau">3 · Est-ce le délai, ou seulement l'âge ?</div>
<div class="bloc2"><div class="carte"><p class="q">Taux d'absence (%) par âge et par délai. Plus foncé = plus d'absences. Cases de moins de 30 rendez-vous grisées.</p><svg id="g-grille" viewBox="0 0 560 260"></svg></div>
<aside class="cote"><h4>Ce que ça répond</h4><ul id="c-grille"></ul></aside></div>
<div class="bandeau">4 · Les absents attendent-ils plus longtemps ?</div>
<div class="bloc2"><div class="carte"><p class="q">Boîte = la moitié centrale des rendez-vous, trait = médiane, point = moyenne, moustaches = de 5 % à 95 %. Suit le filtre d'âge.</p><svg id="g-box" viewBox="0 0 560 260"></svg><p class="note" id="n-box" style="display:none"></p></div>
<aside class="cote"><h4>Ce que ça répond</h4><ul id="c-box"></ul></aside></div>
</section>

<section class="onglet" id="t-sa">
<div class="bandeau">1 · Le SMS réduit-il les absences, à délai égal ?</div>
<div class="bloc2"><div class="carte"><p class="q">Avec et sans SMS, délai par délai. Le jour même, aucun SMS n'est envoyé : une seule barre.</p><div class="lg"><i style="background:#9DB4CE"></i>Pas de SMS<i style="background:#F58518"></i>SMS reçu</div><svg id="g-sms" viewBox="0 0 560 240"></svg><p class="note" id="n-sms"></p></div>
<aside class="cote"><h4>Ce que ça répond</h4><ul id="c-sms"></ul></aside></div>
<div class="bandeau">2 · Les patients avec aide s'absentent-ils plus ?</div>
<div class="bloc2"><div class="carte"><p class="q">Comparaison des deux groupes dans la sélection.</p><svg id="g-aide" viewBox="0 0 560 240"></svg><p class="note" id="n-aide"></p></div>
<aside class="cote"><h4>Ce que ça répond</h4><ul id="c-aide"></ul></aside></div>
<div class="bandeau">3 · Où se concentrent les absences ?</div>
<div class="bloc2"><div class="carte"><p class="q">Part des rendez-vous (bleu) et part des absences (orange) pour chaque délai.</p><div class="lg"><i style="background:#9DB4CE"></i>Part des rendez-vous<i style="background:#F58518"></i>Part des absences</div><svg id="g-part" viewBox="0 0 560 240"></svg><p class="note" id="n-part"></p></div>
<aside class="cote"><h4>Ce que ça répond</h4><ul id="c-part"></ul></aside></div>
</section>

<section class="onglet" id="t-de">
<div class="desc"><b>Onglet 4 : Détail.</b> Tous les groupes de la sélection, avec leur taux d'absence. Clique sur un titre de colonne pour trier.</div>
<div class="carte"><div class="filtres" style="padding-top:0"><label>Rechercher<input id="f-txt" placeholder="ex. 18-34, SMS reçu…"></label></div>
<div class="tw"><table class="d" id="tab"></table></div><div class="cnt" id="cnt"></div></div>
</section>

<section class="onglet" id="t-me">
<div class="desc"><b>Onglet 5 : Méthode et limites.</b> D'où viennent les chiffres, comment ils ont été calculés et comment les lire.</div>
<div class="grille">
<div class="bloc"><b>Les données</b><ul>
<li>Source : Kaggle, « Medical Appointment No Shows Dataset » (publié par marwandiab, issu d'un projet du Nanodegree Data Analysis d'Udacity).</li>
<li>Rendez-vous du système de santé public brésilien, d'après la description du jeu de données.</li>
<li>110 527 rendez-vous (110 521 après nettoyage), 14 colonnes. Une ligne = un rendez-vous : un même patient peut en avoir plusieurs.</li>
<li>Licence non précisée : utilisé à des fins d'apprentissage et de portfolio.</li></ul>
<b>Ma démarche d'analyse</b><ol>
<li><b>Décrire</b> : taux d'absence par groupe (âge, délai, aide, SMS) avec des requêtes SQL (GROUP BY).</li>
<li><b>Comparer les facteurs</b> : écart entre le groupe le plus et le moins absent.</li>
<li><b>Chercher les biais</b> : un écart peut venir d'un troisième facteur.</li>
<li><b>Comparer à égalité</b> : à âge égal, puis à délai égal.</li>
<li><b>Rester prudente</b> : des liens observés, pas des causes ; groupes trop petits signalés.</li></ol>
<b>Pistes d'action (à tester, pas des résultats)</b><ol>
<li>Cibler les rendez-vous pris plus d'une semaine à l'avance avec un rappel renforcé.</li>
<li>Prévoir une liste d'attente pour remplir les créneaux libérés, comme on cherche un remplaçant quand un poste se libère.</li>
<li>Porter une attention particulière aux 18-34 ans avec un rendez-vous lointain.</li>
<li>Tester l'effet du SMS avec une expérience (SMS envoyé à un échantillon tiré au hasard), car ces données ne permettent pas de trancher.</li></ol></div>
<div class="bloc"><b>Limites</b><ul>
<li>Données brésiliennes de 2016 sur environ 6 semaines : à ne pas transposer telles quelles à un hôpital français.</li>
<li>Liens observés, pas des causes. Les écarts n'ont pas été testés statistiquement.</li>
<li>Une ligne est un rendez-vous, pas un patient (environ 1,8 rendez-vous par patient) : les rendez-vous d'un même patient ne sont pas indépendants.</li>
<li>Variables mal documentées (aide, absence « True/False », handicap de 0 à 4).</li>
<li>Facteurs contrôlés deux à deux seulement ; on ne sait pas qui reçoit un SMS ; le motif de consultation est absent.</li></ul>
<b>Pour aller plus loin</b><ul>
<li>Analyser le quartier, le jour de la semaine et les maladies chroniques.</li>
<li>Tester la significativité des écarts ; construire un modèle de prédiction du risque d'absence.</li></ul>
<b>Ajouts pour ce tableau de bord</b><ul>
<li>La courbe par semaine et la distribution du délai (boîte à moustaches) complètent l'analyse du notebook (section 8).</li></ul>
<table class="d" style="margin-top:10px"><tr><th>Variable</th><th>Définition</th></tr>
<tr><td>Absent</td><td>1 si « No-show » = Yes (hypothèse du projet), 0 sinon</td></tr>
<tr><td>Délai</td><td>Jours entre la prise de rendez-vous et le rendez-vous</td></tr>
<tr><td>Tranches d'âge</td><td>Moins de 18, 18-34, 35-49, 50-64, 65 et +</td></tr>
<tr><td>Tranches de délai</td><td>Même jour, 1-7, 8-30, plus de 30 jours</td></tr>
<tr><td>Aide</td><td>Variable « scholarship » (1 = bénéficie d'une aide), mal documentée</td></tr>
<tr><td>SMS</td><td>Au moins un SMS envoyé au patient</td></tr>
<tr><td>Taux d'absence</td><td>Rendez-vous manqués ÷ rendez-vous du groupe × 100</td></tr></table></div></div>
</section>
</main>
<footer>Habiba El Bali · Code et notebook : github.com/habibaelbali/missed_appointment · Page générée le __DATE__ par src/dashboard.py</footer>
<div id="tip"></div>
<script>
const D=__DONNEES__;
const BLEU="#9DB4CE",ORANGE="#F58518",NS="http://www.w3.org/2000/svg";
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
function donut(id,parts,centre,sous){const s=$(id);s.innerHTML="";const cx=100,cy=100,R=80,r=52,tot=parts.reduce((a,p)=>a+p.v,0);
  if(!tot){el(s,"text",{x:cx,y:cy,"text-anchor":"middle"},"–");return}
  let ang=-Math.PI/2;const vis=parts.filter(p=>p.v>0);
  const pt=(rad,a)=>[cx+rad*Math.cos(a),cy+rad*Math.sin(a)];
  parts.forEach(p=>{if(p.v<=0)return;const da=2*Math.PI*p.v/tot,a1=ang+da;let d;
    if(vis.length===1){d="M "+cx+" "+(cy-R)+" A "+R+" "+R+" 0 1 1 "+(cx-.01)+" "+(cy-R)+" L "+(cx-.01)+" "+(cy-r)+" A "+r+" "+r+" 0 1 0 "+cx+" "+(cy-r)+" Z"}
    else{const [x0,y0]=pt(R,ang),[x1,y1]=pt(R,a1),[x2,y2]=pt(r,a1),[x3,y3]=pt(r,ang),L=da>Math.PI?1:0;
      d="M "+x0+" "+y0+" A "+R+" "+R+" 0 "+L+" 1 "+x1+" "+y1+" L "+x2+" "+y2+" A "+r+" "+r+" 0 "+L+" 0 "+x3+" "+y3+" Z"}
    const e=el(s,"path",{d,fill:p.c});survol(e,"<b>"+p.nom+"</b><br>"+nf(p.v)+" ("+f(100*p.v/tot)+")");ang=a1});
  el(s,"text",{x:cx,y:cy+4,"text-anchor":"middle",style:"font-size:20px;font-weight:700"},centre);
  el(s,"text",{x:cx,y:cy+20,"text-anchor":"middle"},sous);
  parts.forEach((p,i)=>{el(s,"rect",{x:215,y:70+i*24,width:11,height:11,fill:p.c,rx:2});el(s,"text",{x:232,y:80+i*24},p.nom);el(s,"text",{x:232,y:93+i*24,style:"font-weight:700"},f(100*p.v/tot)+" · "+nf(p.v))})}
function grille(){const s=$("g-grille");s.innerHTML="";const ml=95,mt=26,cw=(560-ml-8)/D.delais.length,ch=36,F=$("f-delai").value;
  s.setAttribute("viewBox","0 0 560 "+(mt+ch*D.ages.length+6));const rr=filtre("age","delai");
  const val=D.ages.map(a=>D.delais.map(d=>{const [n,x]=somme(rr.filter(r=>r.a===a&&r.d===d));return {n,t:pc(x,n)}}));
  const mx=Math.max(1,...val.flat().map(v=>v.t||0));
  D.delais.forEach((d,j)=>el(s,"text",{x:ml+j*cw+cw/2,y:16,"text-anchor":"middle"},d));
  D.ages.forEach((a,i)=>{el(s,"text",{x:ml-8,y:mt+i*ch+ch/2+4,"text-anchor":"end"},a);
    D.delais.forEach((d,j)=>{const v=val[i][j],ok=v.n>=30&&v.t!=null,o=ok?.1+.9*v.t/mx:0;
      const r=el(s,"rect",{x:ml+j*cw+2,y:mt+i*ch+2,width:cw-4,height:ch-4,rx:4,fill:ok?"rgba(245,133,24,"+o+")":"#e2e8f0",stroke:(a===$("f-age").value||d===F)?"#0f172a":"none"});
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
function tendance(){const s=$("g-tend");s.innerHTML="";const rows=filtre("sem"),W=1100,H=250,m={l:40,r:10,t:18,b:42};
  const g=D.semaines.map((lab,i)=>{const [n,x]=somme(rows.filter(r=>r.w===i));return {nom:lab,n,x,t:pc(x,n)}});
  const mx=Math.max(10,...g.map(d=>d.t||0))*1.25,y=v=>H-m.b-v/mx*(H-m.t-m.b),bw=(W-m.l-m.r)/g.length,nmax=Math.max(1,...g.map(d=>d.n));
  grid(s,m,W,H,mx,y);
  g.forEach((d,i)=>{const h=d.n/nmax*(H-m.t-m.b)*.35,x=m.l+i*bw+bw*.25,b=el(s,"rect",{x,y:H-m.b-h,width:bw*.5,height:h,fill:"#dbe2ea",rx:2});
    survol(b,"<b>Semaine du "+d.nom+"</b><br>"+nf(d.n)+" rendez-vous<br>"+f(d.t));el(s,"text",{x:m.l+i*bw+bw/2,y:H-m.b+16,"text-anchor":"middle"},d.nom)});
  const pts=g.map((d,i)=>d.t==null?null:[m.l+i*bw+bw/2,y(d.t),d]).filter(Boolean);
  if(pts.length>1)el(s,"polyline",{points:pts.map(p=>p[0]+","+p[1]).join(" "),fill:"none",stroke:ORANGE,"stroke-width":2.5});
  pts.forEach(([px,py,d])=>{const c=el(s,"circle",{cx:px,cy:py,r:5,fill:d.n<30?"#fff":ORANGE,stroke:ORANGE,"stroke-width":2});
    survol(c,"<b>Semaine du "+d.nom+"</b><br>Absence : "+f(d.t)+"<br>"+nf(d.n)+" rendez-vous");el(s,"text",{x:px,y:py-9,"text-anchor":"middle","font-weight":"bold"},c1(d.t))});
  const v=g.filter(d=>d.t!=null&&d.n>=30);$("n-tend").textContent=v.length>1?"Taux hebdomadaire entre "+f(Math.min(...v.map(d=>d.t)))+" et "+f(Math.max(...v.map(d=>d.t)))+" (semaines de 30 rendez-vous ou plus).":"Pas assez de semaines pour voir une tendance."}
function boite(){const s=$("g-box");s.innerHTML="";const B=D.box[$("f-age").value||"Tous âges"],W=560,H=260,m={l:46,r:10,t:18,b:42};
  const arr=[["Présents",B.present,BLEU],["Absents",B.absent,ORANGE]];const mx=Math.max(10,...arr.map(a=>a[1]?a[1].p95:0))*1.1,y=v=>H-m.b-v/mx*(H-m.t-m.b);
  for(let t=0;t<=mx;t+=Math.ceil(mx/5/5)*5){el(s,"line",{x1:m.l,x2:W-m.r,y1:y(t),y2:y(t),stroke:"#e2e8f0"});el(s,"text",{x:m.l-5,y:y(t)+4,"text-anchor":"end"},t)}
  el(s,"text",{x:12,y:H/2,transform:"rotate(-90 12 "+H/2+")","text-anchor":"middle"},"Délai (jours)");
  arr.forEach(([nom,st,c],i)=>{const cx=m.l+(i+.5)*(W-m.l-m.r)/2,w=70;el(s,"text",{x:cx,y:H-m.b+16,"text-anchor":"middle"},nom);if(!st)return;
    const g=el(s,"g",{});el(s,"line",{x1:cx,x2:cx,y1:y(st.p5),y2:y(st.p95),stroke:"#475569"});
    const r=el(s,"rect",{x:cx-w/2,y:y(st.q3),width:w,height:Math.max(1,y(st.q1)-y(st.q3)),fill:c,opacity:.85,rx:3});
    el(s,"line",{x1:cx-w/2,x2:cx+w/2,y1:y(st.med),y2:y(st.med),stroke:"#0f172a","stroke-width":2.5});
    el(s,"circle",{cx,cy:y(st.moy),r:4,fill:"#fff",stroke:"#0f172a"});
    [st.p5,st.p95].forEach(v=>el(s,"line",{x1:cx-12,x2:cx+12,y1:y(v),y2:y(v),stroke:"#475569"}));
    survol(r,"<b>"+nom+"</b> ("+nf(st.n)+" rdv)<br>Médiane : "+c1(st.med)+" j · moyenne : "+c1(st.moy)+" j<br>50 % centraux : "+c1(st.q1)+" à "+c1(st.q3)+" j<br>5 % à 95 % : "+c1(st.p5)+" à "+c1(st.p95)+" j")});
  $("c-box").innerHTML=B.present&&B.absent?"<li><b>"+(B.absent.med>B.present.med?"Oui.":"Pas ici.")+"</b> Délai médian : "+c1(B.absent.med)+" jours pour les absents contre "+c1(B.present.med)+" pour les présents.</li><li>Moyenne : "+c1(B.absent.moy)+" contre "+c1(B.present.moy)+" jours.</li>"+(B.absent.med>B.present.med?"<li>La boîte des absents est décalée vers la droite : ils avaient pris rendez-vous plus tôt.</li>":""):"<li>–</li>";$("n-box").textContent=B.present&&B.absent?"Délai médian : "+c1(B.absent.med)+" jours pour les absents contre "+c1(B.present.med)+" pour les présents.":"–"}
let tri={k:"n",asc:false};
const COLS=[["a","Tranche d'âge"],["d","Délai"],["ha","Aide"],["sa","SMS"],["n","Rendez-vous"],["x","Absents"],["t","Taux d'absence"]];
function tableau(){const m=new Map();filtre().forEach(r=>{const k=[r.a,r.d,r.h,r.s].join("|"),o=m.get(k)||{a:r.a,d:r.d,h:r.h,s:r.s,n:0,x:0};o.n+=r.n;o.x+=r.x;m.set(k,o)});
  let L=[...m.values()].map(o=>({...o,t:pc(o.x,o.n),ha:o.h?"Avec aide":"Sans aide",sa:o.s?"SMS reçu":"Pas de SMS",oa:D.ages.indexOf(o.a),od:D.delais.indexOf(o.d)}));
  const q=$("f-txt").value.toLowerCase();if(q)L=L.filter(o=>(o.a+" "+o.d+" "+o.ha+" "+o.sa).toLowerCase().includes(q));
  const cle={a:"oa",d:"od"}[tri.k]||tri.k;
  L.sort((u,v)=>{const A=u[cle],B=v[cle];return (typeof A==="number"?(A??-1)-(B??-1):String(A).localeCompare(String(B),"fr"))*(tri.asc?1:-1)});
  const t=$("tab");t.innerHTML="";const hr=t.insertRow();
  COLS.forEach(([k,n])=>{const th=document.createElement("th");th.textContent=n+(tri.k===k?(tri.asc?" ▲":" ▼"):"");th.onclick=()=>{tri.asc=tri.k===k?!tri.asc:false;tri.k=k;tableau()};hr.appendChild(th)});
  const mx=Math.max(1,...L.map(o=>o.t||0));
  L.slice(0,300).forEach(o=>{const r=t.insertRow();[o.a,o.d,o.ha,o.sa,nf(o.n),nf(o.x),f(o.t)].forEach((v,i)=>{const c=r.insertCell();c.textContent=v;if(i>=4)c.className="num";
    if(i===6&&o.t!=null)c.style.background="linear-gradient(90deg,rgba(245,133,24,.28) "+(100*o.t/mx)+"%,transparent "+(100*o.t/mx)+"%)"})});
  $("cnt").textContent=nf(L.length)+" lignes"+(L.length>300?" (300 affichées)":"")}
function maj(){const rows=filtre(),[n,x]=somme(rows),tg=taux(D.cube);
  $("k-rdv").textContent=nf(n);$("k-abs").textContent=nf(x);$("k-abs2").textContent=n?f(pc(x,n))+" des rendez-vous":"–";
  $("k-taux").textContent=f(pc(x,n));$("k-pat").textContent=nf(D.patients);
  const e=n?pc(x,n)-tg:null;$("k-ecart").textContent=e==null?"–":(e>=0?"+":"")+c1(e)+" pt vs moyenne globale ("+f(tg)+")";
  const dl=groupe(filtre("delai"),"d",D.delais),ag=groupe(filtre("age"),"a",D.ages),ai=groupe(filtre("aide"),"h",[1,0],["Avec aide","Sans aide"]);
  barres("g-delai",dl,taux(filtre("delai")));barres("g-age",ag,taux(filtre("age")));barres("g-aide",ai,taux(filtre("aide")));
  const dd=dl.filter(z=>z.taux!=null&&z.rdv>=30),mn=Math.min(...dd.map(z=>z.taux)),mxd=Math.max(...dd.map(z=>z.taux));
  $("k-gap").textContent=dd.length>1?c1(mxd-mn):"–";
  $("n-delai").textContent=dd.length>1?"Écart entre le délai le plus bas ("+f(mn)+") et le plus haut ("+f(mxd)+").":"Choisis « Tous » pour le délai afin de comparer.";
  const g=ag.filter(z=>z.taux!=null&&z.rdv>=30);$("n-age").textContent=g.length>1?"Écart entre la tranche la plus basse ("+f(Math.min(...g.map(z=>z.taux)))+") et la plus haute ("+f(Math.max(...g.map(z=>z.taux)))+").":"Choisis « Tous » pour l'âge afin de comparer.";
  const aa=ai.filter(z=>z.taux!=null&&z.rdv>=30);$("n-aide").textContent=aa.length==2?"Avec aide : "+f(aa[0].taux)+" · sans aide : "+f(aa[1].taux)+". Écart faible comparé à celui du délai.":"Choisis « Tous » pour l'aide afin de comparer.";
  donut("g-d1",[{nom:"Présents",v:n-x,c:BLEU},{nom:"Absents",v:x,c:ORANGE}],f(pc(x,n)),"d'absence");
  const s1=groupe(filtre("sms"),"s",[1,0]);donut("g-d2",[{nom:"SMS reçu",v:s1[0].rdv,c:ORANGE},{nom:"Pas de SMS",v:s1[1].rdv,c:BLEU}],nf(s1[0].rdv+s1[1].rdv),"rendez-vous");
  const a1=groupe(filtre("aide"),"h",[1,0]);donut("g-d3",[{nom:"Avec aide",v:a1[0].rdv,c:ORANGE},{nom:"Sans aide",v:a1[1].rdv,c:BLEU}],nf(a1[0].rdv+a1[1].rdv),"rendez-vous");
  const L=(id,a)=>{$(id).innerHTML=a.map(t=>"<li>"+t+"</li>").join("")};
  L("c1",n?["<b>"+f(pc(x,n))+"</b> des rendez-vous sont manqués, soit environ <b>1 sur "+Math.round(n/Math.max(x,1))+"</b>.",nf(x)+" rendez-vous manqués sur "+nf(n)+" : autant de créneaux perdus.",e==null?"":"Par rapport à la moyenne globale ("+f(tg)+") : "+(e>=0?"+":"")+c1(e)+" point.","Un patient peut avoir plusieurs rendez-vous ("+nf(D.patients)+" patients distincts au total)."].filter(Boolean):["Aucun rendez-vous dans cette sélection."]);
  tendance();grille();boite();sms();part();tableau();
  L("c3",[$("n-tend").textContent,"Les premières et dernières semaines sont incomplètes : à lire avec prudence.","Si la courbe reste plate, le phénomène est stable dans le temps."])}
(function(){const all=D.cube,tg=taux(all),dl=groupe(all,"d",D.delais),ag=groupe(all,"a",D.ages),ai=groupe(all,"h",[1,0]),
  amp=a=>Math.max(...a.map(z=>z.taux))-Math.min(...a.map(z=>z.taux)),aH=ag.reduce((u,v)=>v.taux>u.taux?v:u),aB=ag.reduce((u,v)=>v.taux<u.taux?v:u),
  g=(d,k)=>taux(all.filter(r=>r.d===d&&r.s===k)),sb=taux(all.filter(r=>r.s===0)),sa=taux(all.filter(r=>r.s===1)),
  dif=d=>(g(d,1)-g(d,0)>=0?"+":"−")+c1(Math.abs(g(d,1)-g(d,0))),
  jeune=r=>["Moins de 18","18-34","35-49"].includes(r.a),
  ok50=D.delais.filter(d=>d!=="Même jour").every(d=>taux(all.filter(r=>r.d===d&&jeune(r)))>taux(all.filter(r=>r.d===d&&!jeune(r)))),
  dernier=D.delais[D.delais.length-1],premier=D.delais[0],
  tousAges=D.ages.every(a=>taux(all.filter(r=>r.a===a&&r.d===dernier))>taux(all.filter(r=>r.a===a&&r.d===premier))),
  Q=[["Le délai change-t-il les absences ?","Oui","",f(dl[0].taux)+" → "+f(dl[3].taux),"du jour même à plus de 30 jours"],
  ["L'âge change-t-il les absences ?","Un peu","p",f(aH.taux)+" vs "+f(aB.taux),aH.nom+" contre "+aB.nom],
  ["Délai ou seulement l'âge ?","Le délai",tousAges?"":"p","Le délai",tousAges?"joue dans toutes les tranches d'âge":"joue dans la plupart des tranches d'âge"],
  ["Le SMS réduit-il les absences ?","Pas démontré","n",f(sa)+" vs "+f(sb),"brut"+(sa>sb?" (trompeur)":"")+". À délai égal : "+dif("1-7 jours")+" / "+dif("8-30 jours")+" / "+dif("Plus de 30 jours")+" pts"],
  ["L'aide change-t-elle les absences ?",Math.abs(ai[0].taux-ai[1].taux)<5?"Écart faible":"Écart net","n",f(ai[0].taux)+" vs "+f(ai[1].taux),"avec aide contre sans aide"]];
  Q.forEach(t=>{const e=document.createElement("div");e.className="fait";e.innerHTML="<small>"+t[0]+"</small><span class='vd "+t[2]+"'>"+t[1]+"</span><b>"+t[3]+"</b><span>"+t[4]+"</span>";$("faits").appendChild(e)});
  $("c2").innerHTML=["<b>Le délai</b> est le facteur le plus lié aux absences : "+f(dl[0].taux)+" le jour même contre "+f(dl[3].taux)+" au-delà de 30 jours.","<b>L'âge</b> joue moins ("+c1(amp(ag))+" points d'écart).","<b>Le SMS</b> ne peut pas être jugé avec ces données : la comparaison brute est trompeuse.","Ce sont des liens observés, pas des causes."].map(t=>"<li>"+t+"</li>").join("");
  const LL=(id,a)=>{$(id).innerHTML=a.map(t=>"<li>"+t+"</li>").join("")},
  sh=(r,k)=>nf(somme(r)[k]),
  tp=D.delais.length-1,
  pA=dl[tp].abs/somme(all)[1]*100,pR=dl[tp].rdv/somme(all)[0]*100;
  LL("c-delai",["<b>"+(dl[3].taux>dl[0].taux+2?"Oui.":"Écart faible.")+"</b> "+f(dl[0].taux)+" d'absence le jour même contre "+f(dl[3].taux)+" au-delà de 30 jours ("+c1(amp(dl))+" points).","Lien observé, pas une cause démontrée.","Hypothèse : un rendez-vous pris pour le jour même répond à un besoin pressant ; un rendez-vous lointain est plus facile à oublier. Le motif de consultation n'est pas dans les données : je ne peux pas le vérifier."]);
  LL("c-age",["<b>Un peu.</b> "+aH.nom+" : "+f(aH.taux)+" ; "+aB.nom+" : "+f(aB.taux)+" ("+c1(amp(ag))+" points).","L'écart est plus faible que celui du délai.","Les données ne disent pas pourquoi : disponibilité et type de consultation peuvent jouer."]);
  LL("c-grille",[tousAges?"<b>Le délai.</b> Il est associé à plus d'absences dans toutes les tranches d'âge : ce n'est pas seulement un effet de l'âge.":"<b>Le délai</b> joue dans la plupart des tranches d'âge.",ok50?"Hors jour même, les moins de 50 ans s'absentent davantage que les 50 ans et plus.":"",
   "Je n'ai croisé que deux facteurs : d'autres (quartier, motif de consultation) peuvent jouer."].filter(Boolean));
  LL("c-sms",["<b>Pas démontré.</b> En brut : "+f(sa)+" d'absence avec SMS contre "+f(sb)+" sans"+(sa>sb?" (trompeur : les SMS partent surtout pour les rendez-vous lointains)":"")+".","À délai égal : "+dif("1-7 jours")+" (1-7 j), "+dif("8-30 jours")+" (8-30 j), "+dif("Plus de 30 jours")+" (plus de 30 j) points.","Je ne sais pas qui reçoit un SMS ni selon quels critères : ces données ne permettent pas de trancher."]);
  LL("c-aide",["<b>Écart "+(Math.abs(ai[0].taux-ai[1].taux)<5?"faible":"net")+".</b> Avec aide : "+f(ai[0].taux)+" ; sans aide : "+f(ai[1].taux)+" ("+c1(Math.abs(ai[0].taux-ai[1].taux))+" points).","Les patients avec aide sont plus jeunes et ont des délais un peu plus courts.","La variable est mal documentée : à interpréter avec prudence."]);
  LL("c-part",["<b>"+dl[tp].nom+" :</b> "+pR.toFixed(1).replace(".",",")+" % des rendez-vous mais "+pA.toFixed(1).replace(".",",")+" % des absences.","Quand la part des absences dépasse celle des rendez-vous, ce délai est « sur-représenté » dans les absences."]);
})();
document.querySelectorAll("#onglets button").forEach(b=>b.onclick=()=>{document.querySelectorAll("#onglets button").forEach(x=>x.classList.toggle("on",x===b));
  document.querySelectorAll(".onglet").forEach(s=>s.classList.toggle("on",s.id==="t-"+b.dataset.t))});
$("csv").onclick=()=>{const l=["tranche_age;tranche_delai;aide;sms;semaine;rendez_vous;absents"].concat(D.cube.map(r=>[r.a,r.d,r.h,r.s,D.semaines[r.w],r.n,r.x].join(";")));
  const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([l.join("\n")],{type:"text/csv"}));a.download="absences_agregees.csv";a.click()};
["f-age","f-delai","f-aide","f-sms","f-sem"].forEach(i=>$(i).onchange=maj);$("f-txt").oninput=tableau;
$("reset").onclick=()=>{["f-age","f-delai","f-aide","f-sms","f-sem"].forEach(i=>$(i).value="");$("f-txt").value="";maj()};
maj();
</script></html>"""

page = (MODELE.replace("__DONNEES__", json.dumps(DONNEES, ensure_ascii=False))
        .replace("__PERIODE__", "Rendez-vous du " + DONNEES["periode"])
        .replace("__DATE__", date.today().strftime("%d/%m/%Y")))
SORTIE.parent.mkdir(exist_ok=True)
SORTIE.write_text(page, encoding="utf-8")
print("Page écrite :", SORTIE)
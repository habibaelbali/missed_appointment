# Rendez-vous médicaux manqués : qui s'absente, et dans quelles conditions ?

Analyse de 110 521 rendez-vous médicaux (Python, SQL, pandas, matplotlib, statsmodels) pour
comprendre ce qui est associé aux absences et proposer des pistes d'action simples.

[Tableau de bord interactif](https://habibaelbali.github.io/missed_appointment/) et
[synthèse en une page](https://habibaelbali.github.io/missed_appointment/synthese.html).

## Les pages HTML
- [Tableau de bord interactif](https://habibaelbali.github.io/missed_appointment/) : 4 onglets,
  filtres (âge, délai, aide, SMS, semaine) et export CSV. Fichier : `docs/index.html`.
- [Synthèse en une page](https://habibaelbali.github.io/missed_appointment/synthese.html) :
  les résultats essentiels en un coup d'œil. Fichier : `docs/synthese.html`.

Les deux fichiers fonctionnent aussi hors ligne : il suffit de les télécharger et de les
ouvrir dans un navigateur.

## Pourquoi ce projet
Dans un hôpital, un rendez-vous manqué est un créneau perdu pour le patient, pour
l'équipe soignante et pour ceux qui attendaient une place. Anticiper une absence pour
mieux planifier est un problème que l'on retrouve dans beaucoup de secteurs, dont le
remplacement de postes que je connais par mon entourage : quand quelqu'un est absent,
il faut trouver vite une solution pour combler le vide.

Comprendre quand et chez qui les absences sont les plus fréquentes pourrait aider
l'équipe soignante à mieux gérer les créneaux, et à éviter de refaire à la main des
tâches de réorganisation qui prennent du temps.

## Questions
1. Quelle part des rendez-vous est manquée ?
2. Quelles tranches d'âge s'absentent le plus ?
3. Un long délai d'attente augmente-t-il les absences ?
4. Le fait de bénéficier d'une aide joue-t-il un rôle ?
5. Le SMS de rappel est-il associé à moins d'absences ?
6. Quand on compare à profil égal, quels facteurs restent associés aux absences ?

## Données
- Source : [Medical Appointment No Shows Dataset](https://www.kaggle.com/datasets/marwandiab/medical-appointment-no-shows-dataset)
  (Kaggle, issu d'un projet du Nanodegree Data Analysis d'Udacity).
- 110 527 rendez-vous, 110 521 après nettoyage, du système de santé public brésilien
  (d'après la description du jeu de données), concernant 62 298 patients distincts,
  du 29 avril au 8 juin 2016.
- Licence non précisée : utilisé ici à des fins d'apprentissage et de portfolio.
- Les données ne sont pas dans ce dépôt : le notebook les télécharge avec `kagglehub`.

## Méthode
1. **Exploration et nettoyage (pandas)** : aucun doublon ; 6 lignes impossibles
   supprimées (1 âge négatif, 5 rendez-vous antérieurs à leur prise) ; dates converties ;
   création du délai d'attente et de la variable `absent` (1 = absent).
2. **Analyse (SQL, SQLite)** : taux d'absence par groupe avec `GROUP BY` et `CASE WHEN`.
3. **Contrôle des biais** : quand deux groupes diffèrent par autre chose que le facteur
   étudié, je compare à âge égal ou à délai égal.
4. **Graphiques (matplotlib)**.
5. **Régression logistique (statsmodels)** : pour vérifier que le délai reste important
   quand on garde les autres facteurs identiques.
6. **Pages web** : la synthèse et le tableau de bord sont générés par deux scripts Python
   (`src/synthese.py` et `src/dashboard.py`).

## Résultats
- **Environ 1 rendez-vous sur 5 est manqué** : 22 314 sur 110 521, soit 20,2 %.
- **Parmi les facteurs étudiés, le délai d'attente est celui qui fait le plus varier le
  taux** : 4,6 % pour un rendez-vous le jour même, 33,0 % au-delà de 30 jours (28,4 points
  d'écart, contre 8,5 pour l'âge et 3,9 pour l'aide).

![Taux d'absence selon le délai](images/absence_par_delai.png)

- **L'âge compte, surtout pour les rendez-vous lointains** : les 18-34 ans s'absentent le
  plus (24,0 %), les 65 ans et plus le moins (15,5 %). Au-delà de 30 jours, l'écart entre
  tranches atteint 16,5 points (40,0 % contre 23,5 %).

![Taux d'absence selon l'âge et le délai](images/absence_age_x_delai_grille.png)

- **Les rendez-vous avec aide sont un peu plus manqués** (23,7 % contre 19,8 %), et l'écart
  reste visible à âge égal et à délai égal.
- **Le SMS illustre un piège de comparaison** : brut, les rendez-vous avec SMS semblent
  plus manqués (27,6 % contre 16,7 %). Mais les SMS concernent surtout les rendez-vous
  lointains ; à délai égal, ils s'absentent autant ou moins (de -0,6 à -7,3 points).

![SMS et délai](images/absence_sms_par_delai.png)

- **Le modèle va dans le même sens** : à profil comparable, un rendez-vous à plus de
  30 jours a environ 30 points d'absence de plus qu'un rendez-vous le jour même.
  L'alcoolisme et l'aide pèsent aussi, mais beaucoup moins. Le détail est dans le notebook
  et dans l'onglet « Méthode et modèle » du tableau de bord.

## Pistes d'action (à tester, ce ne sont pas des résultats)
1. Cibler les rendez-vous pris plus d'une semaine à l'avance avec un rappel renforcé.
2. Prévoir une liste d'attente pour remplir les créneaux libérés, comme on cherche un
   remplaçant quand un poste se libère.
3. Porter une attention particulière aux 18-34 ans avec un rendez-vous lointain.
4. Tester l'effet du SMS avec une expérience (envoi à un échantillon tiré au hasard),
   car ces données ne permettent pas de trancher.

## Limites
- Données brésiliennes de 2016 sur environ 6 semaines : à ne pas transposer telles
  quelles à un hôpital français.
- Ce sont des liens observés, pas des causes, y compris avec le modèle.
- Une ligne est un rendez-vous, pas un patient (environ 1,8 rendez-vous par patient).
- Variables mal documentées (aide, absence « True/False », handicap de 0 à 4).
- On ne sait pas qui reçoit un SMS ni pourquoi ; le motif de consultation est absent.
- Le modèle est simple et ne sait pas bien prédire une absence individuelle (AUC de 0,72).

## Pour aller plus loin
Analyser le lieu de consultation, tenir compte des rendez-vous répétés d'un même patient
dans le modèle, tester un modèle plus riche et comparer avec un test aléatoire du SMS.

## Reproduire le projet
```bash
pip install pandas matplotlib statsmodels kagglehub jupyter
jupyter notebook notebooks/projet_missed_appointment.ipynb
```
Exécuter les cellules de haut en bas (*Kernel > Restart and Run All*).

Pour régénérer les pages web (après avoir lancé le notebook, qui télécharge les données) :
```bash
python src/synthese.py
python src/dashboard.py
```

## Structure
```
missed_appointment/
├── data/        (créé par le notebook, non versionné)
├── docs/        (pages publiées : index.html = tableau de bord, synthese.html)
├── images/      (graphiques)
├── notebooks/projet_missed_appointment.ipynb
├── src/         (scripts qui génèrent les pages)
└── README.md
```
# Rendez-vous médicaux manqués : qui s'absente, et dans quelles conditions ?

Analyse de 110 521 rendez-vous médicaux (Python, SQL, pandas, matplotlib) pour
comprendre ce qui est associé aux absences et proposer des pistes d'action simples.

Tableau de bord interactif : habibaelbali.github.io/missed_appointment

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

## Données
- Source : [Medical Appointment No Shows Dataset](https://www.kaggle.com/datasets/marwandiab/medical-appointment-no-shows-dataset)
  (Kaggle, issu d'un projet du Nanodegree Data Analysis d'Udacity).
- 110 527 rendez-vous et 110 521 après nettoyage ,du système de santé public brésilien (d'après la description du
  jeu de données), concernant 62 299 patients distincts, du 29 avril au 8 juin 2016.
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

## Résultats
- **Environ 1 rendez-vous sur 5 est manqué** : 22 314 sur 110 521, soit 20,2 %.
- **LParmi les facteurs étudiés, le délai d'attente est celui qui fait le plus varier le taux** : 4,6 % pour un
  rendez-vous le jour même, 33,0 % au-delà de 30 jours (28,4 points d'écart, contre 8,5
  pour l'âge et 3,9 pour l'aide).

![Taux d'absence selon le délai](images/absence_par_delai.png)

- **L'âge compte, surtout pour les rendez-vous lointains** : les 18-34 ans s'absentent le
  plus (24,0 %), les 65 ans et plus le moins (15,5 %). Au-delà de 30 jours, l'écart entre
  tranches atteint 16,5 points (40,0 % contre 23,5 %).

![Taux d'absence selon l'âge et le délai](images/absence_age_x_delai_grille.png)

- **Les patients avec aide s'absentent un peu plus** (23,7 % contre 19,8 %), et l'écart
  reste visible à âge égal et à délai égal.
- **Le SMS illustre un piège de comparaison** : brut, les rendez-vous avec SMS semblent
  plus manqués (27,6 % contre 16,7 %). Mais les SMS concernent surtout les rendez-vous
  lointains ; à délai égal, ils s'absentent autant ou moins (de -0,6 à -7,3 points).

![SMS et délai](images/absence_sms_par_delai.png)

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
- Ce sont des liens observés, pas des causes. Les écarts n'ont pas été testés
  statistiquement.
- Une ligne est un rendez-vous, pas un patient (environ 1,8 rendez-vous par patient).
- Variables mal documentées (aide, absence « True/False », handicap de 0 à 4).
- Facteurs contrôlés deux à deux seulement ; on ne sait pas qui reçoit un SMS ni
  pourquoi ; le motif de consultation est absent.

## Pour aller plus loin
Analyser le lieu de consultation, le jour de la semaine et les maladies chroniques,
tester la significativité des écarts, construire un modèle de prédiction du risque
d'absence.

## Reproduire le projet
```bash
pip install pandas matplotlib kagglehub jupyter
jupyter notebook notebooks/projet_missed_appointment.ipynb
```
Exécuter les cellules de haut en bas (*Kernel > Restart and Run All*).

## Structure
```
missed_appointment/
├── data/        (créé par le notebook, non versionné)
├── images/      (graphiques)
├── notebooks/projet_missed_appointment.ipynb
└── README.md
```
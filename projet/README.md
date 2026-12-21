# Retrouver mes vêtements par la SVD : la recherche de Lin & Laine refaite avec les mathématiques du module

Complète le [README principal](../README.md). Auteur : Mehdi Lafay.

> **Repères pour qui ne connaît pas mes autres cours.** *R5.10* est un autre module (« Nouvelles bases de données »),
> dont le projet noté 2 est un site de vente de vêtements fictif, *Lin & Laine* (67 produits). Il avait une recherche
> « par le sens » faite avec *mpnet*, un modèle d'embedding (un réseau de neurones qui transforme un texte en vecteur
> de nombres). La partie A refait cette recherche avec les outils de ce module, sans réseau de neurones. La partie B
> utilise les annonces collectées par un programme à moi, la *veille Wiimote*. Tout est expliqué dans la section
> « Contexte » du [README principal](../README.md#contexte--ce-que-le-dépôt-cite-dautres-cours-et-de-mes-projets).

Avec mpnet, sur mes 16 questions de clients, la bonne réponse sort première 12 fois et dans les 5 premières 16 fois.
Ce module m'a appris ce qu'il y a *sous* ce genre de bibliothèque : j'ai refait la recherche **à la main**, avec les
outils des trois TP, et je mesure ce que ça donne.

**Question : la SVD, sur ce catalogue, retrouve-t-elle ce que mpnet retrouve, et à partir de quel rang k ?**
Réponse : presque, mais pas grâce à la SVD. Un TF-IDF écrit à la main fait 11 en tête / 13 dans le top 5 ; la SVD
n'ajoute qu'une question dans le top 5, parce que le spectre du catalogue est presque plat. Ce qui apporte plus,
c'est d'apprendre le poids de chaque champ de la fiche, et même ce gain reste dans le bruit sur 16 questions.

## Deux parties

| Partie | Données | Question | README |
|---|---|---|---|
| **A** : ce fichier | catalogue Lin & Laine (67 produits, 16 + 20 questions), repris de R5.10 | la SVD retrouve-t-elle ce que mpnet retrouve ? | ici |
| **B** : `wiimote/` | **2 569 annonces Leboncoin et Vinted que j'ai collectées moi-même** avec ma veille Wiimote, étiquetées par la lecture de leurs photos | le texte d'une annonce prédit-il ce que montrent ses photos, et combien de lectures de photos peut-on éviter ? | [`wiimote/README.md`](wiimote/README.md) |

La partie B est la plus ambitieuse : données réelles, bruitées, déséquilibrées (6,4 % de vraies Plus), mêmes outils
(TF-IDF, SVD, régression, duaux, seuil du pas) et mêmes précautions (validation hors échantillon, hyperparamètres
choisis à l'intérieur des plis). Résultat : texte seul AUC 0,86 ; **avec prix et site, AUC 0,93 et 65 % des annonces
écartées sans lire leurs photos, en gardant 95 % des vraies Plus** ; la SVD n'aide toujours pas, mais son spectre a
ici une vraie structure (39 valeurs au-dessus du bruit, contre 9 pour le catalogue).

## En bref (partie A)

Texte « simple » (nom, catégorie, description), comme dans R5.10. Chiffres tirés de `resultats/`.

| Recherche | En tête | Top 5 | Comment c'est mesuré |
|---|---:|---:|---|
| mpnet (R5.10, référence) | 12 / 16 | 16 / 16 | mon projet précédent |
| TF-IDF complet, sans SVD | 11 / 16 | 13 / 16 | réglage décidé à l'avance |
| LSA, k = 56 (90 % de l'énergie) | 11 / 16 | 14 / 16 | k décidé sans regarder les questions |
| Poids égaux sur 4 champs | 10 / 16 | 14 / 16 | une question à la fois hors échantillon |
| Poids des champs appris par gradient | 11 / 16 | 14 / 16 | une question à la fois hors échantillon |
| LSA, k = 39 (meilleur k vu sur les 16 questions) | 12 / 16 | 15 / 16 | **flatteur** : choisi en regardant les réponses |
| Meilleure des 544 configurations vues | 13 / 16 | 14 / 16 | **trop flatteur**, voir la validation croisée |

Sur **20 questions neuves**, écrites après les réglages et jamais utilisées pour en choisir un ([détail](RESULTATS.md#vingt-questions-neuves)) :
TF-IDF complet 13 en tête / 16 dans le top 5 ; LSA k = 56 12 / 16 ; poids appris sur les 16 anciennes 12 / 14 ;
poids égaux 8 / 15. Ces 20 questions sont plus faciles que les anciennes (voir leurs limites).

- **Écart à mpnet non démontrable.** Sur le score par question (2 en tête, 1 dans le top 5, 0 sinon), le TF-IDF
  complet est à −0,25 par question, intervalle à 95 % [−0,69 ; +0,19], 3 questions mieux et 5 moins bien, test
  des signes p = 0,73. Je ne peux dire ni que mon calcul fait aussi bien, ni qu'il fait moins bien : 16 questions
  ne suffisent pas ([détail](RESULTATS.md#pourquoi-la-svd-naide-presque-pas)).
- **Spectre presque plat** : il faut k = 56 sur 67 pour garder 90 % de l'énergie, et ce chiffre est stable
  (0,85 ± 0,01 du nombre de produits sur 200 sous-échantillons de 80 %, 0,84 sur le catalogue complet).
- **Le rang à 90 % de l'énergie est celui du bruit** : en mélangeant les colonnes de la matrice, on trouve k = 57
  contre 56 ; seules 9 valeurs singulières (2 à 10) dépassent la bande du hasard. Le choix k = 56 est donc une
  convention, pas une structure découverte ([détail](RESULTATS.md#pourquoi-la-svd-naide-presque-pas)).
- **Poids appris stables** d'une question retirée à l'autre : description 14,9 (écart-type 0,6), catégorie 2,9
  (0,2), nom 1,1 (0,1), usages 0,9 (0,04). Ce que dit le client se retrouve dans la description.
- **Choisir sur 16 questions trompe** : mesuré sur des questions jamais vues, le réglage choisi parmi 544 vaut
  11,6 sur 16, contre 12,0 sans aucun réglage (mpnet : 14,0).

## Principes

Chaque brique reprend un TP du module.

| Brique | Fichier | TP |
|---|---|---|
| TF-IDF à la main, SVD tronquée, recherche dans l'espace de rang k | `lsa.py` | TP1 |
| Spectre, rang effectif, Eckart-Young, seuil de stockage | `analyse.py` | TP1 |
| Graphe de produits proches, PageRank, produits liés par marche personnalisée | `produits_lies.py` | TP2 |
| Recherche par régression, descente de gradient, seuil 2/L, conditionnement | `moindres_carres.py` | TP3 |
| Nombres duaux (dérivation automatique) | `duaux.py` | TP3 |
| Poids par champ appris par gradient, seuil du pas, validation hors échantillon | `apprentissage.py` | TP3 |
| Mon TF-IDF et ma SVD contre scikit-learn | `comparaison_bibliotheque.py` | TP1 |
| Validation croisée, intervalle de confiance, stabilité | `validation_croisee.py`, `incertitude.py` | : |

## Stack

Python 3.10 ou plus (testé en 3.12), numpy, scipy, matplotlib, networkx, scikit-learn. Aucun réseau, aucune clé.

## Démarrage

Les deux fichiers de données (`catalogue-lin-et-laine.json`, `questions-test.json`) viennent de l'archive de mon
projet R5.10 et sont **dans le dépôt**, dans `projet/data/` (le catalogue est l'export fourni avec le sujet de R5.10).

```bash
cd projet
python evaluer.py                 # balayage des 544 configurations (quelques secondes)
python validation_croisee.py      # 12 870 coupes
python analyse.py                 # spectre, figures, tableau par question
python produits_lies.py
python analyse_regression.py      # régression, descente de gradient, seuil 2/L
python comparaison_bibliotheque.py
python incertitude.py             # intervalles de confiance, stabilité du rang
python analyse_apprentissage.py   # poids par champ, seuil du pas (environ 3 minutes)
python questions_neuves.py        # 20 questions neuves, aucun réglage dessus
python bruit.py                   # spectre réel contre spectre de colonnes mélangées
```

## Vérifications

```bash
python -m unittest discover tests -t . -v    # 47 tests
cd .. && ruff check                           # lint sévère, aucune remarque
```

## Résultats détaillés

Les tableaux, les chiffres et les explications de chaque mesure sont dans [`RESULTATS.md`](RESULTATS.md) :

- [Validation croisée des réglages](RESULTATS.md#validation-croisée-des-réglages)
- [Pourquoi la SVD n'aide presque pas](RESULTATS.md#pourquoi-la-svd-naide-presque-pas)
- [Apprendre le poids de chaque champ (TP3 : duaux, descente de gradient, seuil du pas)](RESULTATS.md#apprendre-le-poids-de-chaque-champ-tp3--duaux-descente-de-gradient-seuil-du-pas)
- [Vingt questions neuves](RESULTATS.md#vingt-questions-neuves)
- [Écart à mpnet et stabilité](RESULTATS.md#écart-à-mpnet-et-stabilité)
- [Produits liés par marche aléatoire (TP2)](RESULTATS.md#produits-liés-par-marche-aléatoire-tp2)
- [Recherche par régression et descente de gradient (piste qui n'a pas marché)](RESULTATS.md#recherche-par-régression-et-descente-de-gradient-piste-qui-na-pas-marché)
- [Mon code comparé à scikit-learn](RESULTATS.md#mon-code-comparé-à-scikit-learn)

## Décisions et alternatives

| Décision | Alternatives écartées | Raison |
|---|---|---|
| k = 56 (90 % de l'énergie) | k réglé sur les questions (39 : 12 / 15), rang plein, k ≈ 10 (valeurs au-dessus du bruit) | décidé avant les mesures, sans regarder les questions ; le réglage fin ne tient pas en validation croisée, et le test du bruit montre que 56 est une convention |
| TF-IDF avec idf lissé | idf brut | identique à scikit-learn, jamais nul |
| Poids `exp(θ)`, pénalité 0,1, pas 1,0, 100 itérations | poids de signe libre, pas plus grands | poids positifs ; pas sous le seuil 2/L = 1,39 lu sur la perte ; valeurs fixées avant la mesure hors échantillon |
| Une question retirée à la fois pour les poids | coupe 8 / 8 | chaque question est jugée par un modèle qui ne l'a jamais vue |
| Validation croisée 8 / 8 pour les réglages | choisir sur les 16 questions | sinon j'annonçais 13 / 16 en tête, qui ne tient pas |
| Régression gardée dans le rendu | la retirer | elle explique pourquoi le cosinus suffit (même classement quand λ grandit) |
| Données du R5.10 versionnées dans `data/` | les demander à l'archive | le dépôt se lance tel quel |

## Structure

| Fichier | Rôle |
|---|---|
| `RESULTATS.md` | tableaux et explications de chaque mesure de la partie A |
| `catalogue.py` | lit et nettoie le catalogue (mêmes règles que l'importeur de R5.10) |
| `lsa.py` | tokenisation, TF-IDF à la main, SVD, recherche (`ModeleLSA`) |
| `evaluer.py` | les 16 questions, filtres (`prix_max`, `en_stock`, `categorie`), 544 configurations → `resultats/balayage.csv` |
| `validation_croisee.py` | 12 870 coupes 8/8 → `resultats/validation-croisee.csv` |
| `incertitude.py` | bootstrap, test des signes, stabilité du rang → `resultats/incertitude.csv` |
| `analyse.py` | spectre, Eckart-Young, question par question, prétraitement ; écrit les figures |
| `produits_lies.py` | graphe de voisins, PageRank, produits liés → `resultats/produits-lies.csv` |
| `moindres_carres.py`, `analyse_regression.py` | recherche par régression, descente de gradient, seuil 2/L → `resultats/regression.csv` |
| `bruit.py` | spectre contre colonnes mélangées → `resultats/bruit.csv` |
| `questions_neuves.py` | test sur 20 questions neuves → `resultats/questions-neuves.csv` |
| `duaux.py` | classe `Dual` (dérivation automatique) |
| `apprentissage.py`, `analyse_apprentissage.py` | poids par champ appris par gradient, seuil du pas, hors échantillon → `resultats/poids-appris.csv` |
| `comparaison_bibliotheque.py` | mon TF-IDF et ma SVD contre scikit-learn |
| `data/` | le catalogue et les 16 questions, copiés de mon projet R5.10, et les 20 questions neuves |
| `tests/` | 47 tests `unittest` |
| `resultats/` | sorties (`*.sortie.txt`) et CSV ; `reference-mpnet.csv` copié de `R5.10/mesures/resultats/qualite-mpnet-simple.json` |
| `figures/` | spectre, qualité selon k |
| `wiimote/`, `donnees_publiques/`, `resultats_wiimote/` | partie B : voir [`wiimote/README.md`](wiimote/README.md) |

## Contexte

Projet personnel du module Modélisations mathématiques (R5.Real.12), groupe S5 FI-B, fait seul. Ce qui est repris des TP, de R5.10 et des bibliothèques : [`SOURCES.md`](../SOURCES.md).

## Ce que j'ai relu et corrigé

- **« été » était un mot vide.** Ma liste contenait « ete », le participe du verbe être : elle supprimait aussi la
  saison, donc la question 10 (« pédaler en plein été ») perdait un mot clé. Trouvé par un test, corrigé, toutes les
  mesures relancées.
- **Mon test de rang plein était faux, pas le code.** J'avais écrit que les scores avec k = rang plein étaient *égaux*
  à ceux sans SVD. Ils sont proportionnels : la question perd la part de son vecteur hors de l'espace des produits.
  Le classement est identique, et le test vérifie maintenant ça.
- **`Vt` est déjà transposée.** Ici l'oubli lève une erreur (`Vt` fait 67 × 603, pas carrée) ; au TP1 elle l'était et
  la faute passait sans bruit. Un test le fige.
- **Choisir k sur les questions me trompait.** Sans validation croisée, j'aurais annoncé 13 / 16 en tête.
- **Mon étiquette « baisse » pour le pas était trompeuse.** À 2,0 et à 5,0 la perte « baisse » aussi, mais elle ne se
  pose pas au minimum. Le verdict distingue maintenant « converge », « oscille au-dessus du minimum » et « diverge ».
- **Ma prédiction d'itérations était trop pessimiste** de 0 à 18 % (45 prédites contre 41 mesurées à λ = 1) : elle
  compte le temps de réduire l'erreur d'un facteur 1e-10, alors que je m'arrête sur le gradient.
- **Une piste abandonnée.** La régression ne fait pas mieux que le cosinus ([détail](RESULTATS.md#recherche-par-régression-et-descente-de-gradient-piste-qui-na-pas-marché)).

## Usage d'un assistant

J'ai utilisé un assistant (Claude Code) pour écrire le code des TP et du projet, et les premières versions des
README, à partir de mes consignes : suivre la démarche de mon projet R5.10, un sujet qui me ressemble, un lint
sévère, des README découpés. Ce qui a été vérifié :

- chaque résultat des trois TP, comparé au « résultat attendu » de l'énoncé ; deux exercices (TP3 1.1 et 5.2) ne
  collaient pas au premier essai et ont été corrigés ;
- les chiffres de tous les README, relus un par un contre les sorties des scripts : plusieurs phrases fausses ont été
  corrigées (le meilleur k, le contenu de la question 1, les produits les plus centraux) ;
- 47 tests, dont un qui a trouvé le bug des mots vides et un test mal écrit, corrigé ;
- le dépôt entier relancé depuis une archive dans un dossier neuf, sur deux machines (Linux x86 et macOS ARM).

Le sujet, la question posée à la SVD, la comparaison à mon propre projet R5.10 et les limites sont les miens.

## Limites

- 16 questions et 67 produits : toute différence d'un point est dans le bruit, et l'écart à mpnet n'est pas
  démontrable. Les 16 questions ont été écrites pour R5.10 et j'ai choisi mpnet parmi quatre variantes en les
  regardant : la référence est un peu flattée.
- Le gain des poids appris est de +1 en tête sur les anciennes questions et de +4 sur les neuves, mais le test des signes ne le distingue pas du bruit (p = 0,75 sur les neuves) ; la stabilité des poids est le résultat le plus solide.
- Les 20 questions neuves et leurs réponses acceptées sont un jugement fait à la main sur le catalogue (pas de
  vrais clients), écrit en connaissant les fiches : elles sont plus faciles que les anciennes et ne remplacent pas un
  vrai jeu de test. Elles sont à relire par moi avant de s'y fier.
- Mots vides et racine (retirer s/x) maison et grossiers ; une vraie racinisation (Snowball) ferait peut-être mieux.
  Je ne l'ai pas essayé.
- Les « produits liés » ne sont pas évalués par des clients, seulement par la catégorie, qui est une mesure grossière.
- Les comparaisons avec mpnet reposent sur ses résultats de R5.10, relevés le 18/12 ; je ne l'ai pas relancé.
- Mes nombres duaux ne font que le mode direct, une dérivée à la fois : 4 poids, c'est 4 passes ; sur beaucoup de
  paramètres, il faudrait le mode inverse (non vu au TP3, non fait ici).
- Résultat principal négatif : la SVD n'aide presque pas ici. Je l'ai gardé tel quel plutôt que de chercher un
  réglage qui le cache.

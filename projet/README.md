# Retrouver mes vêtements par la SVD : la recherche de Lin & Laine refaite avec les mathématiques du module

Complète le [README principal](../README.md). Auteur : Mehdi Lafay.

> **Repères pour qui ne connaît pas mes autres cours.** *R5.10* est un autre module (« Nouvelles bases de données »),
> dont le projet noté 2 est un site de vente de vêtements fictif, *Lin & Laine* (67 produits). Il avait une recherche
> « par le sens » faite avec *mpnet*, un modèle d'embedding (un réseau de neurones qui transforme un texte en vecteur
> de nombres). La partie A refait cette recherche avec les outils de ce module, sans réseau de neurones. La partie B
> utilise les annonces collectées par un programme à moi, la *veille Wiimote*. Tout est expliqué dans la section
> « Contexte » du [README principal](../README.md#contexte--ce-que-le-dépôt-cite-dautres-cours-et-de-mes-projets).

Au projet noté 2 (R5.10, « Lin & Laine »), j'ai construit la recherche « par le sens » de mon site avec un modèle
d'embedding (mpnet) : sur mes 16 questions de clients, la bonne réponse sort première 12 fois et dans les 5
premières 16 fois. Ce module m'a appris ce qu'il y a *sous* ce genre de bibliothèque. J'ai refait la recherche
**à la main**, avec les outils des trois TP, et je mesure ce que ça donne.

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

Sur **20 questions neuves**, écrites après les réglages et jamais utilisées pour en choisir un (voir plus bas) :
TF-IDF complet 13 en tête / 16 dans le top 5 ; LSA k = 56 12 / 16 ; poids appris sur les 16 anciennes 12 / 14 ;
poids égaux 8 / 15. Ces 20 questions sont plus faciles que les anciennes (voir leurs limites).

- **Écart à mpnet non démontrable.** Sur le score par question (2 en tête, 1 dans le top 5, 0 sinon), le TF-IDF
  complet est à −0,25 par question, intervalle à 95 % [−0,69 ; +0,19], 3 questions mieux et 5 moins bien, test
  des signes p = 0,73. Je ne peux dire ni que mon calcul fait aussi bien, ni qu'il fait moins bien : 16 questions
  ne suffisent pas (détail plus bas).
- **Spectre presque plat** : il faut k = 56 sur 67 pour garder 90 % de l'énergie, et ce chiffre est stable
  (0,85 ± 0,01 du nombre de produits sur 200 sous-échantillons de 80 %, 0,84 sur le catalogue complet).
- **Le rang à 90 % de l'énergie est celui du bruit** : en mélangeant les colonnes de la matrice, on trouve k = 57
  contre 56 ; seules 9 valeurs singulières (2 à 10) dépassent la bande du hasard. Le choix k = 56 est donc une
  convention, pas une structure découverte (détail plus bas).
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

### Validation croisée des réglages

`validation_croisee.py`. On coupe les 16 questions en deux moitiés de 8 (12 870 façons), on choisit la
configuration sur une moitié, on la mesure sur l'autre. Score par question : 2 en tête, 1 dans le top 5, 0 sinon
(maximum 16 sur 8 questions).

| Méthode, mesurée sur la moitié jamais vue | Score moyen / 16 |
|---|---:|
| configuration choisie sur l'autre moitié (parmi 544) | 11,6 |
| TF-IDF complet, sans réglage | 12,0 |
| mpnet | 14,0 |

Choisir parmi 544 configurations fait **moins bien** que ne rien régler, et le choix LSA ne bat mpnet que dans 3 %
des coupes. Avec 16 questions, une configuration gagnante sur 16 est surtout une configuration qui a eu de la chance.

### Pourquoi la SVD n'aide presque pas

- **Le spectre est presque plat.** La matrice (67 produits × 603 mots) est de rang plein (67). Plus grande valeur
  singulière 1,64, plus petite 0,68 : rapport de 2,4. Il faut k = 24 pour 50 % de l'énergie, 56 pour 90 %, 66
  pour 99 % (`figures/spectre.png`). À k = 56 on stocke encore 93 % de la matrice : la troncature ne comprime presque
  rien. C'est la leçon de la photographie du TP1 : une matrice qui n'est pas de rang presque faible ne se résume pas
  en quelques couches. 67 fiches très variées n'ont pas de grande structure commune.
- **Elle ne comble pas le vocabulaire manquant.** La question 10 (« pédaler en plein été sans finir trempé de
  sueur ») n'est jamais retrouvée dans le top 5, ni par le TF-IDF complet ni à k = 56 : la fiche du maillot
  cycliste parle de « transpiration » et de « vélo ». La SVD recombine les mots présents ; elle n'invente pas que
  « sueur » est proche de « transpiration ». mpnet y arrive (rang 2) parce qu'il a appris ces rapprochements ailleurs.
- **Ce qu'elle apporte quand même.** À k = 56, elle remonte au rang 4 deux questions que le TF-IDF complet rate : la 2
  (« couche légère sous ma veste ») et la 9 (protéger les *mains*, alors que la fiche des moufles parle de
  « doigts »). Elle perd la 4 (« il pleut des cordes »). Gain net : une question de plus dans le top 5, aucune de
  plus en tête.
- **Elle réussit parfois là où mpnet échoue.** Question 1 (« crêtes en hiver, manteau qui coupe le vent ») : mpnet
  place la bonne réponse 3e, le TF-IDF la place 1re, parce que « crêtes », « coupe » et « vent » sont mot pour mot
  dans la fiche du manteau Loden Jura. C'est de la correspondance de mots, pas de la compréhension. Voir
  `resultats/par-question.csv`.
- **Théorème vérifié sur mes données.** L'erreur relative de la troncature, lue dans les valeurs singulières jetées,
  coïncide avec l'erreur mesurée en reconstruisant : écart maximal 3,3e-16 sur tous les k (Eckart-Young). Avec
  k = rang plein, le classement ne change pas : une rotation conserve les cosinus entre produits.
- **Le spectre est-il distinguable du hasard ?** `bruit.py` : en mélangeant chaque mot indépendamment entre les
  produits (la fréquence de chaque mot est gardée, pas ses cooccurrences) et en recalculant 200 fois, on obtient un
  spectre presque identique : plus grande valeur singulière 1,64 contre 1,64 [1,62 ; 1,67], et k à 90 % de l'énergie de
  56 contre 57 [56 ; 57]. Seules les valeurs singulières 2 à 10 dépassent la bande à 95 % du bruit, et de peu (la
  2e : 1,42 contre 1,30 à 1,40). **Le rang à 90 % de l'énergie (56) est donc le rang du bruit**, pas celui d'une
  structure : le critère « énergie » que j'ai pris pour fixer k n'a rien de sémantique ici. Il reste de l'ordre de
  9 directions au-dessus du hasard, ce qui va avec le fait que k = 39 ou 40 fait aussi bien que k = 56, et que
  k = 10 garde 8 en tête / 13 dans le top 5 sur les anciennes questions et 9 / 15 sur les neuves (calcul fait après
  coup, à titre d'illustration seulement).
- **Le prétraitement compte autant que k.** Sans SVD, selon texte, mots vides et racines, on passe de 10 à 12 en
  tête et de 13 à 15 dans le top 5 (`analyse.py`, dernière partie). Retirer les mots vides déplace trois questions
  (2, 4 et 12) dans des sens opposés ; je ne l'ai pas expliqué plus loin.

### Apprendre le poids de chaque champ (TP3 : duaux, descente de gradient, seuil du pas)

`duaux.py`, `apprentissage.py`, `analyse_apprentissage.py`. Le score d'un produit est `somme_f w_f · cos(question,
champ f)` sur 4 champs (nom, catégorie, description, usages = tags et matières), avec `w_f = exp(θ_f)` pour que les
poids restent positifs. La perte est l'entropie croisée d'un softmax sur les produits : elle baisse quand les
produits acceptés montent, avec une pénalité 0,1 qui tire θ vers 0 (tous les poids vers 1).

- **Le gradient est calculé par nombres duaux** (la classe `Dual` du TP3, exercice sur la dérivation automatique),
  sans aucune dérivée écrite à la main. Il coïncide avec des différences centrées à 2,8e-10 près ; des tests figent
  les règles de calcul des duaux (somme, produit, quotient, puissance, `exp`, `log`).
- **Le seuil du pas se retrouve.** Au minimum, la plus grande courbure vaut L = 1,44 (le gradient est exact, on
  dérive ses différences), donc le seuil prévu est 2/L = 1,39. Mesure de la perte après 100 itérations (minimum
  atteint : 1,623) :

| Pas | Perte finale | Verdict |
|---:|---:|---|
| 0,1 | 1,652 | converge, encore en route |
| 0,5 ; 1,0 ; 1,3 | 1,623 | converge vers le minimum |
| 1,5 ; 2,0 ; 3,0 ; 5,0 | 1,665 ; 1,733 ; 2,137 ; 2,259 | oscille au-dessus du minimum |
| 10 ; 20 | 2,849 ; ∞ | diverge |

  La prédiction 2/L tombe juste : à 1,3 la descente se pose, à 1,5 elle oscille. C'est la séquence du TP3 (point
  fixe, cycles, divergence) sur un problème réel. J'ai fixé le pas à 1,0 et 100 itérations en lisant cette table de
  la *perte*, pas le nombre de questions réussies. Au pas 3,0, la perte finale dépend de la machine (2,137 sur
  x86, 2,231 sur ARM) : au-dessus du seuil la descente est chaotique et les arrondis s'amplifient ; le verdict ne change pas.
- **Hors échantillon.** On retire une question, on apprend sur les 15 autres, on classe la question retirée.
  Poids appris : 11 en tête / 14 dans le top 5 ; poids égaux : 10 / 14. Les poids sont presque identiques d'un pli
  à l'autre (voir « En bref »).
- **Lecture.** La description (poids ≈ 15) porte l'information, la catégorie aide un peu (≈ 3), le nom (≈ 1) et les
  tags et matières (≈ 0,9) presque pas. Le gain de +1 en tête est dans le bruit : je retiens la stabilité des poids,
  pas le point gagné.

### Vingt questions neuves

`questions_neuves.py`, `data/questions-neuves.json`. Les 16 questions de R5.10 ont servi à plusieurs choix (mpnet,
k, prétraitement). Pour avoir un test sans aucun réglage dessus, j'ai écrit 20 questions de plus **après** avoir
fixé les réglages : TF-IDF complet, LSA k = 56 (90 % de l'énergie), poids égaux, et poids des champs appris sur les
16 anciennes uniquement (pas 1,0, 100 itérations). Rien n'est ajusté sur les neuves.

| Recherche | 16 anciennes | 20 neuves |
|---|---:|---:|
| TF-IDF complet | 11 / 13 | 13 / 16 |
| LSA k = 56 | 11 / 14 | 12 / 16 |
| LSA k = 39 (meilleur k sur les anciennes) | 12 / 15 | 11 / 18 |
| Poids égaux sur 4 champs | 10 / 14 (hors échantillon) | 8 / 15 |
| Poids appris sur les 16 anciennes | 11 / 14 (hors échantillon) | 12 / 14 |

(en tête / top 5.) Ce que ça dit :
- Le k = 39, choisi sur les anciennes questions, ne garde pas son avance en tête (11 contre 12 à 13 ailleurs) mais
  met la bonne réponse dans le top 5 dix-huit fois sur vingt : un réglage fin sur 16 questions ne se transfère qu'à
  moitié.
- Les résultats des anciennes questions **se retrouvent** sur des questions que le réglage n'a jamais vues : le
  TF-IDF simple tient, la SVD ne le bat pas (12 contre 13 en tête), et les poids appris font mieux que les poids
  égaux en tête (12 contre 8).
- Poids appris contre égaux, question par question : 6 mieux, 4 moins bien, test des signes p = 0,75. Le gain en
  tête est net (+4), mais le score global par question ne se distingue pas du bruit : je ne vais pas plus loin.
- Deux questions ne sont retrouvées par aucune méthode (« bricoler et jardiner » et « skier toute la journée au
  chaud et au sec ») : le vocabulaire de la fiche est différent (« atelier », « pistes noires ») et il n'y a pas de
  proximité à apprendre avec un TF-IDF.
- **Ces questions sont plus faciles que celles de R5.10** : je les ai écrites en connaissant le catalogue, et
  certaines reprennent des mots de la fiche (« glisser », « chemins », « présentation importante devant des
  clients »). Elles favorisent la correspondance de mots, donc le TF-IDF. mpnet n'a pas été relancé sur elles :
  pas de comparaison avec lui ici.

### Écart à mpnet et stabilité

`incertitude.py`. Bootstrap (10 000 tirages) de la différence de score par question avec mpnet, et test des signes
exact (les égalités sont écartées).

| Recherche | Écart moyen | IC à 95 % | Mieux / moins bien | p |
|---|---:|---|---|---:|
| TF-IDF complet | −0,25 | [−0,69 ; +0,19] | 3 / 5 | 0,73 |
| LSA k = 56 | −0,19 | [−0,56 ; +0,19] | 3 / 5 | 0,73 |
| LSA k = 39 | −0,06 | [−0,38 ; +0,25] | 3 / 4 | 1,00 |

Tous les intervalles contiennent 0. Pour la stabilité de k : 200 sous-échantillons de 80 % des produits donnent un
rang à 90 % de l'énergie de 0,85 ± 0,01 fois le nombre de produits (0,84 sur le catalogue complet).

### Produits liés par marche aléatoire (TP2)

`produits_lies.py`. Chaque produit pointe vers ses 5 plus proches voisins (cosinus dans l'espace LSA de rang 56).
Chaque ligne de la matrice de transition somme à 1 ; il n'y a pas de page sans lien sortant, donc pas de fuite de
masse (le piège du TP2, exercice 2.2).

- Le **PageRank** converge en 62 itérations (amortissement 0,85) et coïncide avec `networkx` à 6e-12. Les cinq
  produits les plus centraux sont deux robes-pulls, deux chemises et une robe-chemise. Corrélation avec le nombre de
  produits qui les citent : 0,89 (tous ont le même nombre de liens sortants).
- L'**amortissement** joue comme au TP2 : 27, 62 et 96 itérations pour 0,5, 0,85 et 0,99, avec un écart entre le plus
  et le moins central de 0,018, 0,036 puis 0,051.
- **Produits liés** (PageRank personnalisé, amortissement 0,5) : part des 3 produits liés de la même catégorie, 53,7 %
  avec la marche, 51,2 % avec les 3 voisins directs, 11,7 % au hasard. L'écart entre les deux premiers est dans le
  bruit avec 67 produits ; les deux sont très au-dessus du hasard.

### Recherche par régression et descente de gradient (piste qui n'a pas marché)

`moindres_carres.py`, `analyse_regression.py`. Au lieu du cosinus, je cherche les poids x des produits qui
reconstruisent la question : minimiser `½‖Aᵀx − q‖² + λ/2‖x‖²`. Le score d'un produit est son poids.

- **Gradient juste** : `A(Aᵀx − q) + λx` coïncide avec des différences centrées à 3,6e-09 près (6,1e-09 sur le
  MacBook) ; un test le fige.
- **Conditionnement** : les courbures sont `σ₁² + λ` et `σ_min² + λ`. Avec `σ₁ = 1,64` et `σ_min = 0,68`, κ = 5,7 sans
  régularisation : c'est le spectre plat vu plus haut, et la descente est rapide.
- **Seuil du pas** : avec λ = 1, la descente converge à `0,5/L` (92 itérations), `1/L` (41), `1,9/L` (207) et ne
  converge pas à `2,05/L`. Le nombre d'itérations mesuré (13, 41, 86, 102 pour λ = 10, 1, 0,1, 0,001) suit l'ordre
  de grandeur de `ln(1e-10) / ln(1 − μ/L)` (13, 45, 101, 120) ; la formule est un peu pessimiste, car mon critère
  d'arrêt porte sur le gradient.
- **Qualité : pas mieux que le cosinus.** 10 en tête / 12 dans le top 5 pour λ ≤ 0,1 ; 11 / 13 pour λ ≥ 1. Quand λ
  grandit, la solution devient proportionnelle à `A q`, donc le même classement que le cosinus : la régularisation
  ne fait que ramener vers lui.

### Mon code comparé à scikit-learn

`comparaison_bibliotheque.py`, même découpage en mots des deux côtés :

| | Écart mesuré |
|---|---|
| matrice TF-IDF (67 × 603) contre `TfidfVectorizer` | 1,1e-16, même vocabulaire |
| 40 premières valeurs singulières contre `TruncatedSVD` (ARPACK) | 2,0e-15 (1,8e-15 sur ARM) |
| scores de recherche à k = 40, 16 questions × 67 produits | 6,7e-15 (8,2e-15 sur ARM) |
| qualité à k = 40 | identique : 12 en tête, 15 dans le top 5 |

L'idf lissé `ln((1+n)/(1+df)) + 1` est celui de scikit-learn : je l'ai choisi pour ça, et l'écart le confirme. Je
n'ai rien réinventé de plus rapide ni de plus juste ; le but est de savoir ce que ces classes calculent.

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

Projet personnel du module Modélisations mathématiques (R5.Real.12), groupe S5 FI-B, fait seul.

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
- **Une piste abandonnée.** La régression ne fait pas mieux que le cosinus (voir plus haut).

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

# Partie A : résultats détaillés

Détail des mesures de la partie A. Le résumé, le démarrage et les limites sont dans le [README du projet](README.md).

## Validation croisée des réglages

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

## Pourquoi la SVD n'aide presque pas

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

## Apprendre le poids de chaque champ (TP3 : duaux, descente de gradient, seuil du pas)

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

## Vingt questions neuves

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

## Écart à mpnet et stabilité

`incertitude.py`. Bootstrap (10 000 tirages) de la différence de score par question avec mpnet, et test des signes
exact (les égalités sont écartées).

| Recherche | Écart moyen | IC à 95 % | Mieux / moins bien | p |
|---|---:|---|---|---:|
| TF-IDF complet | −0,25 | [−0,69 ; +0,19] | 3 / 5 | 0,73 |
| LSA k = 56 | −0,19 | [−0,56 ; +0,19] | 3 / 5 | 0,73 |
| LSA k = 39 | −0,06 | [−0,38 ; +0,25] | 3 / 4 | 1,00 |

Tous les intervalles contiennent 0. Pour la stabilité de k : 200 sous-échantillons de 80 % des produits donnent un
rang à 90 % de l'énergie de 0,85 ± 0,01 fois le nombre de produits (0,84 sur le catalogue complet).

## Produits liés par marche aléatoire (TP2)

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

## Recherche par régression et descente de gradient (piste qui n'a pas marché)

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

## Mon code comparé à scikit-learn

`comparaison_bibliotheque.py`, même découpage en mots des deux côtés :

| | Écart mesuré |
|---|---|
| matrice TF-IDF (67 × 603) contre `TfidfVectorizer` | 1,1e-16, même vocabulaire |
| 40 premières valeurs singulières contre `TruncatedSVD` (ARPACK) | 2,0e-15 (1,8e-15 sur ARM) |
| scores de recherche à k = 40, 16 questions × 67 produits | 6,7e-15 (8,2e-15 sur ARM) |
| qualité à k = 40 | identique : 12 en tête, 15 dans le top 5 |

L'idf lissé `ln((1+n)/(1+df)) + 1` est celui de scikit-learn : je l'ai choisi pour ça, et l'écart le confirme. Je
n'ai rien réinventé de plus rapide ni de plus juste ; le but est de savoir ce que ces classes calculent.

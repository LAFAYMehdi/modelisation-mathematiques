# Projet : retrouver mes vêtements sans réseau de neurones (SVD, TF-IDF, PageRank)

Complète le [README principal](../README.md). Auteur : Mehdi Lafay.

## L'idée

Au projet noté 2 (R5.10, « Lin & Laine »), j'ai construit une recherche « par le sens » avec un modèle
d'embedding (mpnet) : sur mes 16 questions de clients, la bonne réponse sort première 12 fois et dans les
5 premières 16 fois. Ce module m'a appris ce qu'il y a *sous* ce genre de bibliothèque. J'ai donc refait
la recherche **à la main**, avec les outils du cours :

- une matrice produits × mots (TF-IDF écrit à la main) ;
- sa décomposition en valeurs singulières, tronquée au rang k : c'est l'analyse sémantique latente
  (LSA), l'ancêtre des embeddings (TP1) ;
- un graphe de « produits proches » et une marche aléatoire dessus pour proposer des produits liés
  (TP2) ;
- une recherche par régression résolue par descente de gradient, avec son seuil de pas et son
  conditionnement (TP3) ;
- mon TF-IDF et ma SVD comparés à ceux de scikit-learn, avec l'écart mesuré ;
- le même jeu de 16 questions que pour mpnet, pour comparer honnêtement.

**Question posée : la SVD, sur ce catalogue, suffit-elle à retrouver ce que mpnet retrouve, et à partir de
quel rang k ?** Réponse en bref : non, et k ne se règle pas sur 16 questions sans se tromper.

## Résultats

Texte « simple » (nom, catégorie, description), comme dans R5.10. Les chiffres ci-dessous viennent de
`resultats/` ; le détail est dans `resultats/*.sortie.txt`.

| Recherche | En tête | Dans le top 5 |
|---|---:|---:|
| mpnet (mon projet R5.10, référence) | 12 / 16 | 16 / 16 |
| TF-IDF complet, sans SVD (réglage décidé à l'avance) | 11 / 16 | 13 / 16 |
| LSA, k = 56 (90 % de l'énergie, décidé sans regarder les questions) | 11 / 16 | 14 / 16 |
| LSA, k = 39 (meilleur k vu sur les 16 questions) | 12 / 16 | 15 / 16 |
| meilleure des 544 configurations vues sur les 16 questions | 13 / 16 | 14 / 16 |

La dernière ligne est **trop flatteuse** : j'ai choisi la configuration en regardant les réponses. Pour
savoir ce qu'elle vaudrait sur de nouvelles questions, j'ai refait la validation croisée de R5.10 : on
coupe les 16 questions en deux moitiés de 8 (12 870 façons), on choisit la configuration sur une moitié,
et on la mesure sur l'autre. Score par question : 2 si elle sort en tête, 1 si elle sort dans le top 5,
0 sinon (maximum 16 sur 8 questions).

| Méthode, mesurée sur la moitié jamais vue | Score moyen / 16 |
|---|---:|
| configuration choisie sur l'autre moitié (parmi 544) | 11,6 |
| TF-IDF complet, sans réglage | 12,0 |
| mpnet | 14,0 |

Le réglage fin n'aide pas : choisir parmi 544 configurations fait **moins bien** que ne rien régler
(11,6 contre 12,0), et le choix LSA ne bat mpnet que dans 3 % des coupes. Avec 16 questions, une
configuration gagnante sur 16 est surtout une configuration qui a eu de la chance.

### Pourquoi la SVD n'aide presque pas ici

- **Le spectre est presque plat.** La matrice (67 produits × 603 mots) est de rang plein (67). Sa plus
  grande valeur singulière vaut 1,64 et la plus petite 0,68 : un rapport de 2,4 seulement. Il faut
  k = 24 pour 50 % de l'énergie, k = 56 pour 90 %, k = 66 pour 99 % (`figures/spectre.png`). C'est la
  leçon de la photographie du TP1 : une matrice qui n'est pas de rang presque faible ne se résume pas
  en quelques couches. Un catalogue de 67 fiches très variées n'a pas de grande structure commune.
- **Elle ne comble pas le vocabulaire manquant.** La question 10 (« pédaler en plein été sans finir trempé
  de sueur ») n'est jamais retrouvée dans le top 5, ni avec le TF-IDF complet, ni à k = 56 : la fiche du
  maillot cycliste parle de « transpiration » et de « vélo », pas de « sueur » ni de « pédaler ». La
  SVD recombine les mots que les fiches contiennent ; elle n'invente pas que « sueur » est proche de
  « transpiration ». mpnet y arrive (rang 2) parce qu'il a appris ces rapprochements ailleurs.
- **Ce que la SVD apporte quand même.** À k = 56, elle remonte au rang 4 deux questions que le TF-IDF
  complet rate : la 2 (« couche légère sous ma veste ») et la 9 (protéger les *mains* des enfants, alors
  que la fiche des moufles parle de « doigts »). Elle en perd une autre, la 4 (« il pleut des cordes »).
  Gain net : une question de plus dans le top 5, aucune de plus en tête.
- **Elle réussit parfois là où mpnet échoue.** Question 1 (« crêtes en hiver, manteau qui coupe le
  vent ») : mpnet place la bonne réponse 3e ; le TF-IDF la place 1re, parce que « crêtes », « coupe » et
  « vent » sont mot pour mot dans la fiche du manteau Loden Jura. Ce n'est pas de la compréhension, c'est de
  la correspondance de mots. Même chose pour les questions 6 et 14 (rang 1 contre 2). Les 16 questions sont
  dans `resultats/par-question.csv`.
- **Théorème vérifié sur mes données.** L'erreur relative de la troncature, lue dans les valeurs singulières
  jetées, coïncide avec l'erreur mesurée en reconstruisant : écart maximal 3,3e-16 sur tous les k. Et
  avec k = rang plein, la SVD ne change pas le classement (11 / 13 des deux côtés) : une rotation
  conserve les cosinus entre produits.

### Le prétraitement compte plus que k

Sans SVD, selon les choix de texte, de mots vides et de racines, on passe de 10 à 12 en tête et de 13 à
15 dans le top 5 (`analyse.py`, dernière partie), soit autant que ce que k fait varier. Retirer les mots
vides déplace trois questions (2, 4 et 12) dans des sens opposés, pour un point de moins en tête au total.
Je ne l'ai pas expliqué plus loin.

## Produits liés par marche aléatoire (TP2)

`produits_lies.py` : chaque produit pointe vers ses 5 plus proches voisins (cosinus dans l'espace LSA de
rang effectif 56). Chaque ligne de la matrice de transition somme à 1 ; il n'y a pas de page sans lien
sortant, donc pas de fuite de masse (le piège du TP2, exercice 2.2).

- Le **PageRank** converge en 62 itérations (amortissement 0,85) et coïncide avec `networkx` à 6e-12.
  Les cinq produits les plus centraux sont deux robes-pulls, deux chemises et une robe-chemise : des
  produits qui ressemblent à beaucoup d'autres. La corrélation avec le nombre de produits qui les citent est de 0,89 :
  ici le PageRank dit presque la même chose que le simple compte, parce que tous les produits ont le même
  nombre de liens sortants.
- L'**amortissement** joue comme au TP2 : 27, 62 et 96 itérations pour 0,5, 0,85 et 0,99, avec un écart
  entre le plus et le moins central de 0,018, 0,036 puis 0,051.
- **Produits liés** : une marche qui repart toujours du produit consulté (PageRank personnalisé,
  amortissement 0,5). Je mesure la part des 3 produits liés qui sont de la même catégorie : 51,2 % avec
  les 3 voisins directs, 53,7 % avec la marche, 11,7 % au hasard. La marche gagne 2,5 points, ce que 67
  produits ne permettent pas d'affirmer sérieusement ; elle est surtout beaucoup mieux que le hasard.

## Recherche par régression et descente de gradient (TP3)

`moindres_carres.py`, `analyse_regression.py`. Au lieu de classer par cosinus, je cherche les poids x des
produits qui reconstruisent le mieux la question : minimiser `½‖Aᵀx − q‖² + λ/2‖x‖²`. Le score d'un produit est
son poids. La fonction est quadratique, donc tout le TP3 s'applique.

- **Le gradient est juste.** `A(Aᵀx − q) + λx` coïncide avec des différences centrées à 3,6e-09 près (6,1e-09 sur le MacBook) (le pas
  de l'exercice 1.1) ; un test le fige.
- **Le conditionnement est celui de la SVD.** Les courbures de la fonction sont `σ₁² + λ` et `σ_min² + λ`. Sur
  mon catalogue `σ₁ = 1,64` et `σ_min = 0,68` : sans régularisation, κ = 5,7 seulement. C'est la même
  chose que le spectre plat vu plus haut, et ça rend la descente rapide.
- **Seuil du pas.** Avec λ = 1, la descente converge à pas `0,5/L` (92 itérations), `1/L` (41), `1,9/L` (207)
  et ne converge pas à `2,05/L`. Le seuil `2/L` du TP3, exercice 4.1, se retrouve sur un vrai problème.
  Le nombre d'itérations mesuré (13, 41, 86, 102 pour λ = 10, 1, 0,1, 0,001) suit l'ordre de grandeur prédit par
  `ln(1e-10) / ln(1 − μ/L)` (13, 45, 101, 120) ; la prédiction est un peu pessimiste, car mon critère d'arrêt
  porte sur le gradient et non sur l'erreur.
- **Qualité : ça ne bat pas le cosinus.** Pour λ de 0,001 à 0,1, 10 en tête / 12 dans le top 5 ; pour λ ≥ 1,
  11 / 13, comme le TF-IDF simple. Quand λ grandit, la solution devient proportionnelle à `A q`, c'est-à-dire
  le produit scalaire avec chaque fiche, donc le même classement. La régression n'apporte rien de plus, et la
  régularisation ne fait que la ramener vers le cosinus. C'est une piste qui n'a pas marché ; je l'ai gardée
  parce qu'elle montre pourquoi (voir plus bas).

## Mon code comparé à scikit-learn

`comparaison_bibliotheque.py`, même découpage en mots des deux côtés :

| | Écart mesuré |
|---|---|
| matrice TF-IDF (67 × 603) contre `TfidfVectorizer` | 1,1e-16, même vocabulaire |
| 40 premières valeurs singulières contre `TruncatedSVD` (ARPACK) | 2,0e-15 (1,8e-15 sur ARM) |
| scores de recherche à k = 40, 16 questions × 67 produits | 6,7e-15 (8,2e-15 sur ARM) |
| qualité à k = 40 | identique : 12 en tête, 15 dans le top 5 des deux côtés |

L'idf lissé `ln((1+n)/(1+df)) + 1` est justement celui de scikit-learn : je l'ai choisi pour ça, et l'écart
le confirme. Je n'ai donc rien réinventé de plus rapide ni de plus juste ; le but est de savoir ce que
ces deux classes calculent.

## Pourquoi k = 56, et pas un autre

Je ne choisis pas k en regardant les questions. Mon réglage « décidé à l'avance » est le rang qui conserve
90 % de l'énergie (k = 56), lu sur les valeurs singulières. Sa qualité est mesurée sur les 16 questions, qui
n'ont pas servi à le fixer. Pour tout réglage qui s'appuie sur elles (k, mots vides, racines), je ne
retiens que la validation croisée sur moitiés disjointes.

## Fichiers

| Fichier | Rôle |
|---|---|
| `catalogue.py` | lit et nettoie le catalogue (mêmes règles que l'importeur de R5.10) |
| `lsa.py` | tokenisation, TF-IDF à la main, SVD, recherche (`ModeleLSA`) |
| `evaluer.py` | les 16 questions, filtres (`prix_max`, `en_stock`, `categorie`), 544 configurations → `resultats/balayage.csv` |
| `validation_croisee.py` | 12 870 coupes 8/8 → `resultats/validation-croisee.csv` |
| `analyse.py` | spectre, Eckart-Young, question par question, prétraitement ; écrit les figures |
| `produits_lies.py` | graphe de voisins, PageRank, produits liés → `resultats/produits-lies.csv` |
| `moindres_carres.py`, `analyse_regression.py` | recherche par régression, descente de gradient, seuil 2/L → `resultats/regression.csv` |
| `comparaison_bibliotheque.py` | mon TF-IDF et ma SVD contre scikit-learn |
| `data/` | le catalogue et les 16 questions, copiés de mon projet R5.10 (voir « Lancer ») |
| `tests/` | 23 tests `unittest` |
| `resultats/reference-mpnet.csv` | rang de la bonne réponse avec mpnet, copié de `R5.10/mesures/resultats/qualite-mpnet-simple.json` |

## Lancer

Les deux fichiers de données (`catalogue-lin-et-laine.json`, `questions-test.json`) viennent de l'archive de
mon projet R5.10 et sont **dans le dépôt**, dans `projet/data/`, pour que tout se lance tel quel (le catalogue est
l'export fourni avec le sujet de R5.10).

```bash
cd projet
python evaluer.py                 # balayage des 544 configurations (quelques secondes)
python validation_croisee.py      # 12 870 coupes
python analyse.py                 # spectre, figures, tableau par question
python produits_lies.py
python analyse_regression.py      # régression, descente de gradient, seuil 2/L
python comparaison_bibliotheque.py
python -m unittest discover tests -t . -v
```

## Ce que j'ai relu et corrigé

- **« été » était un mot vide.** Ma liste de mots vides contenait « ete », le participe du verbe être. Elle
  supprimait aussi la saison « été », donc la question 10 (« pédaler en plein été ») perdait un mot clé.
  Trouvé par un test (`mots("Une robe légère, pour l'été")`), corrigé, toutes les mesures relancées.
- **Mon test de rang plein était faux, pas le code.** J'avais écrit que les scores avec k = rang plein étaient
  *égaux* à ceux sans SVD. Ils sont proportionnels : la question perd la part de son vecteur qui sort de
  l'espace engendré par les produits. Le classement, lui, est identique, et le test vérifie maintenant ça.
- **`Vt` est déjà transposée.** Ici l'oubli lève une erreur, parce que `Vt` n'est pas carrée (67 × 603) ; au
  TP1, elle l'était et la faute passait sans bruit. Un test le fige.
- **Choisir k sur les questions me trompait.** Voir la validation croisée ci-dessus : sans elle, j'aurais
  annoncé 13 / 16 en tête.
- **Une piste abandonnée.** La régression ne fait pas mieux que le cosinus (voir plus haut). J'espérais qu'une
  question serait mieux expliquée par plusieurs produits à la fois ; sur 67 fiches, ce n'est pas le cas.
- **Prédiction trop optimiste de mes itérations.** Ma formule surestime de 0 à 18 % le nombre d'itérations de la
  descente (45 prédites contre 41 mesurées à λ = 1, 120 contre 102 à λ = 0,001) : elle compte le temps de réduire l'erreur d'un facteur
  1e-10, alors que je m'arrête sur le gradient.

## Usage d'un assistant

J'ai utilisé un assistant (Claude Code) pour écrire le code des TP et du projet, et les premières versions des
README, à partir de mes consignes : suivre la démarche de mon projet R5.10, un sujet qui me ressemble, un lint
sévère, des README découpés. Ce qui a été vérifié :

- chaque résultat des trois TP, comparé au « résultat attendu » de l'énoncé ; deux exercices (TP3 1.1 et 5.2)
  ne collaient pas au premier essai et ont été corrigés ;
- les chiffres de tous les README, relus un par un contre les sorties des scripts : plusieurs phrases fausses
  ont été corrigées (le meilleur k, le contenu de la question 1, les produits les plus centraux) ;
- 23 tests, dont un qui a trouvé le bug des mots vides, et un test mal écrit, corrigé ;
- le dépôt entier relancé depuis une archive dans un dossier neuf, sur deux machines (Linux x86 et macOS ARM).

Le sujet, la question posée à la SVD, la comparaison à mon propre projet R5.10 et les limites sont les miens.

## Limites

- 16 questions et 67 produits : toute différence d'un point est dans le bruit. Les 16 questions ont été
  écrites pour le projet R5.10 et j'ai déjà choisi mpnet parmi quatre variantes en les regardant : la référence mpnet est donc, elle
  aussi, un peu flattée.
- La liste de mots vides et la racine (retirer s/x) sont maison et grossières ; une vraie racinisation
  (Snowball) ferait peut-être mieux. Je ne l'ai pas essayé.
- Les « produits liés » ne sont pas évalués par des clients, seulement par la catégorie, qui est une mesure
  grossière (une robe-pull et un pull peuvent être de bons produits liés).
- Les comparaisons avec mpnet reposent sur ses résultats de R5.10, relevés le 18/12 ; je ne l'ai pas relancé.
- Le projet n'utilise ni dérivation automatique ni nombres duaux : le gradient de la régression est écrit à la
  main et vérifié par différences centrées. Les duaux sont dans le TP3.

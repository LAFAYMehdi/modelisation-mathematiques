# Sources : ce qui vient du cours, de mes autres projets et des bibliothèques

Complète le [README principal](README.md). Auteur : Mehdi Lafay.

## Licence

Ce dépôt reprend et adapte du code du cours de Christophe Guyeux, publié sous licence **CC BY-NC-SA 4.0**
(attribution, pas d'usage commercial, partage dans les mêmes conditions). Le dépôt entier est donc publié sous la même
licence : texte complet dans [`LICENSE`](LICENSE), résumé sur <https://creativecommons.org/licenses/by-nc-sa/4.0/deed.fr>.
Les adaptations sont indiquées fichier par fichier dans les tableaux ci-dessous.

## Le cours de Christophe Guyeux

Les trois énoncés de TP et la grille d'évaluation viennent du cours de Christophe Guyeux (IUT Nord Franche-Comté),
sous licence CC BY-NC-SA 4.0 :

1. TP1, *Ce qu'une matrice sait faire* : <https://cours.gclab.fr/modelisation/tp1-matrice-svd/>
2. TP2, *La marche aléatoire, du graphe au texte* : <https://cours.gclab.fr/modelisation/tp2-marche-aleatoire/>
3. TP3, *Dériver, descendre, diverger* : <https://cours.gclab.fr/modelisation/tp3-gradient-bifurcation/>
4. Évaluation du module : <https://cours.gclab.fr/modelisation/evaluation/>

Chaque énoncé donne du code à lancer ou à compléter, et des blocs « Corrigé » repliables.

### Les TP

Mes solutions aux TP sont **mes réponses aux exercices**, faites avant de consulter les corrigés : je n'ai pas repris de
corrigé dans `tp/`. Ce qui vient du cours, ce sont les **données et le code de départ que l'énoncé fournit** et que j'ai
gardés avec les mêmes noms. Pour écrire les exercices, je me suis aidé de la documentation des fonctions utilisées :
[`np.linalg.svd`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html),
[`matrix_rank`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_rank.html),
[`norm`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html),
[`np.finfo`](https://numpy.org/doc/stable/reference/generated/numpy.finfo.html),
[`default_rng`](https://numpy.org/doc/stable/reference/random/generator.html),
[`scipy.optimize.minimize`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html) et
[`nx.pagerank`](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.link_analysis.pagerank_alg.pagerank.html).

| TP | Fourni par l'énoncé |
|---|---|
| TP1 | `reconstruire`, `puissance_iteree` |
| TP2 | le graphe de 7 pages et sa matrice, `nettoyer`, `pagerank`, `generer` |
| TP3 | la classe `Dual` (`_promouvoir`, `+`, `-`, `*`, `**`), `exp`, `sin`, `gradient`, `rosenbrock`, `descente`, `descente_quadratique`, `iterer`, `f`, `f_prime_exacte` |

Mon script du TP3 ajoute à cela `__truediv__`, `__rtruediv__` et `cos` pour les duaux, et chaque TP a son essai
personnel. Les résultats sont comparés aux « résultats attendus » des énoncés (voir `tp/README.md`).

### Le projet

Pour le projet, **j'ai repris le code des TP et de leurs corrigés** au lieu de le réécrire : c'est le but du projet
(« réutiliser les notions des TP »). Le détail, fichier par fichier :

| Fichier du projet | Repris de | Modification |
|---|---|---|
| `projet/duaux.py` | `Dual` et `gradient` du TP3, étape 2 (énoncé et corrigé) : 7 méthodes sur 10 identiques à celles de mon TP3 (`__init__`, `_promouvoir`, `+`, `-`, `-` à droite, `/` à droite, `**`) | ajout de `exp` et de `log` (la perte logistique en a besoin), division |
| `projet/lsa.py` | SVD tronquée et erreur de rang k, TP1 (étapes 2 et 3) | appliquée à la matrice termes-produits du catalogue |
| `projet/produits_lies.py` | matrice de transition et `pagerank` du TP2 (étapes 1 à 3) | graphe de voisins entre produits |
| `projet/moindres_carres.py`, `projet/wiimote/descente.py` | descente à pas fixe, seuil 2/L, conditionnement, TP3 (étapes 3 et 4) | gradient de ma perte, courbure au minimum |
| `projet/wiimote/modeles.py` | TF-IDF de `lsa.py`, descente du TP3 | régression logistique, AUC, part écartée |

La classe `Dual` du projet est la reprise la plus fidèle ; `produits_lies.pagerank` est adapté (72 % de ressemblance avec
mon TP2), le reste des TP est réutilisé comme outil. Le reste (catalogue, questions, TF-IDF, validation, partie B) est de moi.

## Ce que le projet reprend de R5.10 (« Nouvelles bases de données »)

R5.10 est un autre module, expliqué dans la section « Contexte » du [README principal](README.md#contexte--ce-que-le-dépôt-cite-dautres-cours-et-de-mes-projets).

| Où | Quoi | Origine |
|---|---|---|
| `projet/data/catalogue-lin-et-laine.json` | l'export brut de l'ancien site | fourni avec le sujet de R5.10 |
| `projet/data/questions-test.json` | les 16 questions de clients et leurs réponses acceptées | fournies dans le sujet de R5.10 |
| `projet/resultats/reference-mpnet.csv` | résultats de mpnet par question | copiés de `R5.10/mesures/resultats/qualite-mpnet-simple.json`, relevés le 18/12 ; je n'ai pas relancé mpnet |
| `projet/catalogue.py` | règles de nettoyage du catalogue | celles de l'importeur de mon projet R5.10 |
| `projet/evaluer.py` | mesure « en tête » et « dans le top 5 » | même principe que `mesures/qualite.mjs` de mon projet R5.10 |
| `projet/data/questions-neuves.json` | 20 questions de plus | écrites par moi pour ce rendu, sans rapport avec R5.10 |

## Données de la partie B

2 569 annonces Leboncoin et Vinted collectées par ma veille Wiimote (programme personnel, hors dépôt). Seuls des comptes
de mots sont dans le dépôt : `projet/donnees_publiques/annonces.npz`. Voir `projet/wiimote/README.md`.

## Bibliothèques

| Bibliothèque | Pour quoi |
|---|---|
| numpy | tous les calculs |
| matplotlib, pillow | figures, image du TP1 |
| networkx | **vérification seulement** : comparer mon PageRank et mes marches (TP2, `produits_lies.py`, tests) |
| scikit-learn | **comparaison seulement** (`comparaison_bibliotheque.py`) : mon TF-IDF et ma SVD contre `TfidfVectorizer` et `TruncatedSVD` |
| scipy | `minimize` (BFGS au TP3, L-BFGS pour la partie B, avec mon gradient), `binomtest` (test des signes), `sparse`, `rankdata` |
| nbformat, nbclient, ipykernel | seulement pour fabriquer les carnets (`requirements-carnets.txt`) |

## Assistant

J'ai utilisé un assistant de code pour écrire le code et les premières versions des README. Voir
[`projet/README.md`](projet/README.md#usage-dun-assistant) pour ce qu'il a fait et ce qui a été vérifié.

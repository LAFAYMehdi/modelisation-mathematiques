# Sources : ce qui vient du cours, de mes autres projets et des bibliothèques

Complète le [README principal](README.md). Auteur : Mehdi Lafay.

## Le cours de Christophe Guyeux

Les trois énoncés de TP et la grille d'évaluation viennent du cours de Christophe Guyeux (IUT Nord Franche-Comté),
sous licence CC BY-NC-SA 4.0 :

1. TP1, *Ce qu'une matrice sait faire* : <https://cours.gclab.fr/modelisation/tp1-matrice-svd/>
2. TP2, *La marche aléatoire, du graphe au texte* : <https://cours.gclab.fr/modelisation/tp2-marche-aleatoire/>
3. TP3, *Dériver, descendre, diverger* : <https://cours.gclab.fr/modelisation/tp3-gradient-bifurcation/>
4. Évaluation du module : <https://cours.gclab.fr/modelisation/evaluation/>

Chaque énoncé donne du code à compléter ou à lancer, et des blocs « Corrigé » repliables. **J'ai repris ces corrigés et
ce code de l'énoncé dans mes solutions, et je les ai complétés** : le reste des exercices, les commentaires de
conclusion et les trois essais personnels sont de moi. Ce qui est repris reste sous la licence du cours (citer
l'auteur, pas d'usage commercial, partage des adaptations dans les mêmes conditions).

### Combien est repris, exercice par exercice

Mesure faite en comparant ligne à ligne (espaces et commentaires ignorés, lignes `print` exclues) le code de chaque bloc
« Corrigé » de l'énoncé avec mon script. « Retrouvées » = lignes du corrigé qu'on retrouve à l'identique chez moi.
Un résultat de `0/n` veut dire que ma solution n'a pas le même code que le corrigé (le résultat, lui, est comparé au
« résultat attendu » de l'énoncé, voir `tp/README.md`).

| TP | Étape de l'énoncé | Lignes du corrigé retrouvées |
|---|---|---|
| TP1 | 1. Une image est une matrice | 0/2 |
| TP1 | 2. Valeurs singulières | 2/3 |
| TP1 | 3. Reconstruire au rang k | 5/5 |
| TP1 | 4. La compression qui n'en est pas une | 4/7 |
| TP1 | 5. Le rang effectif avec du bruit | 1/2 |
| TP1 | 6. Choisir sa méthode (deux corrigés) | 3/3 et 4/4 |
| TP2 | 1. Un graphe est une matrice | 0/1 |
| TP2 | 2. Où est-on après n pas ? (deux corrigés) | 0/6 et 1/7 |
| TP2 | 3. PageRank (deux corrigés) | 0/4 et 0/3 |
| TP2 | 4. Le même objet sur du texte | 0/5 |
| TP2 | 5. Générer et compter les bits (deux corrigés) | 1/2 et 1/10 |
| TP3 | 1. Le pas qu'on ne sait pas choisir | 1/11 |
| TP3 | 2. Les nombres duaux (deux corrigés) | 0/3 et 3/12 |
| TP3 | 3. Du gradient à la descente (deux corrigés) | 0/7 et 2/5 |
| TP3 | 4. Le seuil exact du pas (deux corrigés) | 0/5 et 0/5 |
| TP3 | 5. Diverger, mais pas tout de suite (deux corrigés) | 0/6 et 6/10 |

Lecture honnête de ce tableau : **c'est surtout au TP1 que mes solutions suivent les corrigés** (19 lignes sur 24 de
corrigé retrouvées sur les étapes 2 à 6). Aux TP2 et TP3, mon code est le plus souvent différent du corrigé, même quand
il donne le même résultat.

### Code fourni par l'énoncé et gardé tel quel

Les énoncés donnent aussi des fonctions et des données de départ. Je les ai gardées avec les mêmes noms :

| TP | Repris de l'énoncé |
|---|---|
| TP1 | `reconstruire`, `puissance_iteree` |
| TP2 | le graphe de 7 pages et la matrice `A`, `nettoyer`, `pagerank`, `generer` |
| TP3 | la classe `Dual` (`_promouvoir`, `+`, `-`, `*`, `**`), `exp`, `sin`, `gradient`, `rosenbrock`, `descente`, `descente_quadratique`, `iterer`, `f`, `f_prime_exacte` |

Mon script ajoute à cela `__truediv__`, `__rtruediv__` et `cos` pour les duaux, et les essais personnels.

## Ce que le projet reprend des TP

| Fichier du projet | Repris de | Modification |
|---|---|---|
| `projet/duaux.py` | `Dual` et `gradient` du TP3 (étape 2) | ajout de `exp` et de `log`, utilisés par la perte logistique |
| `projet/lsa.py` | SVD tronquée, erreur de rang k, TP1 | appliquée à la matrice termes-produits du catalogue |
| `projet/produits_lies.py` | marche aléatoire et matrice de transition, TP2 | graphe de voisins entre produits |
| `projet/moindres_carres.py`, `wiimote/descente.py` | descente à pas fixe, seuil 2/L, conditionnement, TP3 | gradient de la perte réelle, courbure au minimum |
| `projet/wiimote/modeles.py` | TF-IDF de `lsa.py`, descente du TP3 | régression logistique, AUC, part écartée |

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

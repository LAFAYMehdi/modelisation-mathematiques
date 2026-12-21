# Modélisations mathématiques (R5.Real.12), Mehdi Lafay

Rendu du module de Christophe Guyeux : deux parties séparées, chacune avec son README.

| Dossier | Contenu | README |
|---|---|---|
| `tp/` | mes solutions aux trois TP, en **script et en carnet Jupyter** par séance (avec la sortie obtenue), et trois essais en plus de l'énoncé | [`tp/README.md`](tp/README.md) |
| `projet/` | mon projet en deux parties : (A) retrouver les produits de mon site Lin & Laine par SVD, sans réseau de neurones, et le comparer à R5.10 ; (B) **prédire, depuis le texte de 2 569 annonces que j'ai collectées, ce que montrent leurs photos** | [`projet/README.md`](projet/README.md), [`projet/wiimote/README.md`](projet/wiimote/README.md) |

## En bref

| Ce qui est mesuré | Résultat |
|---|---|
| TP1, TP2, TP3 | tous les « résultats attendus » des énoncés retrouvés (relevé dans `tp/README.md`) |
| Projet : TF-IDF sans SVD, sur mes 16 questions | 11 en tête, 13 dans le top 5 (mpnet, R5.10 : 12 et 16) |
| Projet : meilleure des 544 configurations, sur les 16 questions | 13 en tête, 14 dans le top 5, **trop flatteur** |
| Projet : même choix, mesuré sur des questions jamais vues (validation croisée, 12 870 coupes) | 11,6 sur 16, contre 12,0 sans aucun réglage et 14,0 pour mpnet |
| Projet : spectre de la matrice du catalogue | presque plat (rapport 2,4) : il faut k = 56 pour 90 % de l'énergie, et c'est le rang du bruit (colonnes mélangées : 57) |
| Projet : mon TF-IDF et ma SVD contre scikit-learn | écart de 1e-16 à 7e-15, qualité identique |
| Projet : régression résolue par descente de gradient | seuil de pas 2/L retrouvé, mais ne bat pas le cosinus |
| Projet : poids des champs appris par gradient (nombres duaux), une question retirée à la fois | 11 en tête, 14 dans le top 5 (poids égaux : 10 et 14) ; poids stables ; seuil de pas 2/L = 1,39 retrouvé |
| Projet : écart à mpnet, bootstrap et test des signes | pas de différence démontrable (IC à 95 % [−0,69 ; +0,19], p = 0,73) |
| Projet : 20 questions neuves, aucun réglage dessus | TF-IDF 13 en tête / 16 dans le top 5 ; poids appris 12 / 14 ; poids égaux 8 / 15 (questions plus faciles, voir `projet/README.md`) |
| Projet partie B : 2 569 annonces réelles (Leboncoin, Vinted), validation 5 × 5 plis | texte seul AUC 0,86 ; avec prix et site AUC 0,93, 65 % des annonces écartées à rappel 95 % ; descente : seuil 2/L sûr mais 4,3 fois trop prudent |
| Tests | 47 tests `unittest`, tous verts |
| Lint | Ruff sévère, 0 remarque, aucune exception dans le code |

Question du projet : la SVD suffit-elle à retrouver ce que mon modèle d'embedding retrouvait ? Réponse : presque,
mais pas grâce à la SVD (spectre plat) ; la valeur de k ne se règle pas sur 16 questions sans se tromper, et
l'écart à mpnet n'est pas démontrable sur un si petit jeu. Détail, limites et corrections dans
[`projet/README.md`](projet/README.md).

## Contexte : ce que le dépôt cite d'autres cours et de mes projets

Ce dépôt parle de « R5.10 », de « Lin & Laine », de « mpnet » et de « la veille Wiimote ». Rien de tout cela n'est à
connaître pour le lire ; voici ce que c'est.

| Mot | Ce que c'est |
|---|---|
| **R5.Real.12** | ce module (Modélisations mathématiques, Christophe Guyeux). |
| **R5.10** | un autre module de BUT 3 Informatique, semestre 5 : « Nouvelles bases de données ». Son projet noté 2 est un site de vente de vêtements, **Lin & Laine** (boutique de mode en ligne, fictive : elle vient du sujet). On y reprend l'export brut de l'ancien site (76 fiches, 72 produits annoncés), on le nettoie (67 produits actifs, 5 retirés), on le range dans MongoDB, et on ajoute une recherche « par le sens » : une question de client (« un manteau qui coupe le vent en hiver ») doit faire remonter les bons produits. |
| **mpnet** | le modèle d'embedding que j'ai utilisé à R5.10 (`paraphrase-multilingual-mpnet-base-v2`, tournant en local). Un embedding transforme un texte en un vecteur de nombres, de sorte que deux textes de sens voisin aient des vecteurs voisins ; on classe alors les produits par proximité avec la question. C'est un réseau de neurones appris par d'autres sur de très grandes quantités de texte. Au R5.10, il retrouve la bonne réponse en tête 12 fois sur 16 questions, et dans les 5 premières 16 fois sur 16. |
| **Les 16 questions** | des questions de clients, avec les réponses acceptées, fournies **dans le sujet de R5.10**. Elles servent ici de référence pour comparer ma SVD à mpnet. |
| **Chroma, Redis, Celery, Flask, Node** | la pile technique de R5.10 (base vectorielle, file de tâches, microservice, API). Elle n'est **pas** dans ce dépôt : seuls le catalogue, les 16 questions et le score de mpnet en sont repris, dans `projet/data/` et `projet/resultats/reference-mpnet.csv`. |
| **IA prédictive** | un autre sujet du même enseignant, cité dans la grille de ce module : un projet qui se contente de prédire avec un modèle tout fait en relève. C'est pourquoi la partie B justifie ses choix par les outils du module (SVD, descente de gradient, nombres duaux). |
| **La veille Wiimote** | un programme que j'ai écrit pour moi, **sans lien avec un cours** et avant ce rendu. Il consulte Leboncoin et Vinted toutes les 15 minutes et m'envoie une notification sur le téléphone quand une annonce propose une **Wii Remote Plus officielle à 15 € ou moins l'unité**. Une « Plus » est la manette Nintendo avec le capteur Motion Plus intégré (texte « Wii MotionPlus INSIDE » sur la manette), à ne pas confondre avec l'ancienne manette qui demande un adaptateur externe, avec les copies, ni avec une manette en panne. Les annonces disent presque toutes seulement « Manette Wii » : le programme lit donc les **photos** avec un modèle de vision (un petit modèle trie, un plus gros confirme). Cette lecture coûte du temps et des appels, d'où la question de la partie B : le texte de l'annonce permet-il d'éviter d'en lire une partie ? |

Les données de la partie B sont celles que cette veille a collectées (2 569 annonces) ; seuls des **comptes de mots**
sont dans le dépôt, pas les textes, les vendeurs, les villes ni les liens. Le programme lui-même n'y est pas : il n'est pas
l'objet du rendu.

## Arborescence

```
.
  README.md              ce fichier
  SOURCES.md             ce qui vient du cours, de R5.10 et des bibliothèques
  requirements.txt       numpy, scipy, matplotlib, networkx, pillow, scikit-learn
  ruff.toml              lint sévère
  requirements-carnets.txt  nbformat, nbclient, ipykernel (seulement pour régénérer les carnets)
  tp/                    tp1_matrice_svd.py, tp2_marche_aleatoire.py, tp3_gradient_bifurcation.py, *.sortie.txt,
                         les trois carnets .ipynb correspondants, convertir_en_carnets.py, README.md
  projet/                catalogue.py, lsa.py, evaluer.py, validation_croisee.py, analyse.py, produits_lies.py,
                         moindres_carres.py, analyse_regression.py, comparaison_bibliotheque.py,
                         duaux.py, apprentissage.py, analyse_apprentissage.py, incertitude.py, questions_neuves.py, bruit.py,
                         tests/, resultats/, figures/, data/ (catalogue et questions de R5.10), README.md, RESULTATS.md
                         wiimote/ (partie B : README.md, RESULTATS.md, code)
```

## Lancer

Python 3.10 ou plus.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python tp/tp1_matrice_svd.py
python tp/tp2_marche_aleatoire.py
python tp/tp3_gradient_bifurcation.py
# ou ouvrir tp/tp1_matrice_svd.ipynb, tp2_marche_aleatoire.ipynb, tp3_gradient_bifurcation.ipynb (sorties déjà enregistrées)

cd projet   # les données (projet/data/) sont dans le dépôt
python evaluer.py && python validation_croisee.py && python analyse.py && python produits_lies.py
python analyse_regression.py && python comparaison_bibliotheque.py && python incertitude.py
python analyse_apprentissage.py   # environ 3 minutes
python questions_neuves.py && python bruit.py
python -m unittest discover tests -t . -v
```

Aucune clé d'API, aucun téléchargement, aucun réseau : l'image du TP1 est fournie par matplotlib, et les deux
fichiers du projet (copiés de mon projet R5.10) sont dans `projet/data/`. Les calculs sont déterministes (graine fixée) ; seuls les
temps affichés au TP1 varient d'une machine à l'autre.

## Sources

Ce qui vient du cours de Guyeux (énoncés, code fourni, corrigés repris, avec le détail exercice par exercice), de mon projet R5.10 et des bibliothèques est dans [`SOURCES.md`](SOURCES.md).

## Usage d'un assistant

J'ai utilisé un assistant pour écrire le code et les premières versions des README. Ce qu'il a fait et ce qui a été
vérifié est détaillé dans [`projet/README.md`](projet/README.md#usage-dun-assistant).

## Qualité du code

```bash
pip install ruff
ruff check
```

Ruff avec les familles E, W, F, I, B, UP, SIM, C4, C90, N, S, RET, ARG, ERA, PTH, PL, RUF, BLE et NPY (voir
`ruff.toml`) : 0 remarque, et aucun `noqa` dans le code. Les noms de fichiers, de fonctions et de variables sont
en français, comme les énoncés.

## Machine de test

| | |
|---|---|
| Mac Pro (poste principal) | Intel Xeon E5-2690 v2, 3,0 GHz, 10 cœurs (20 threads), 62 Go de mémoire, Ubuntu 24.04, Python 3.12.3, numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2, networkx 3.7 |
| MacBook Air M3 (contrôle, ARM) | macOS, Python 3.12.14, mêmes versions de numpy, scipy, matplotlib et networkx |

Dépôt testé depuis une archive neuve (`git archive`, sans environnement copié), sur les deux machines : les trois TP,
les dix scripts du projet et les 47 tests passent. Les sorties du projet sont **identiques** à celles du dépôt (balayage,
validation croisée, PageRank), aux derniers chiffres de bruit près : l'écart du gradient à la régression vaut 3,6e-09 sur
le Mac Pro et 6,1e-09 sur le MacBook, les écarts à scikit-learn 2,0e-15 et 6,7e-15 contre 1,8e-15 et 8,2e-15. Au TP1,
seules les décimales de bruit changent (`1,5e-16` au lieu de `3,0e-16` à 50 itérations ; erreur de l'essai `Vt.T` : 1,4026
au lieu de 1,3993), comme l'énoncé le prévoit selon le décodeur JPEG. Le SVD complet y prend 43 ms contre 146 ms sur
le Mac Pro.

Le seul écart de chiffres visible est dans `analyse_apprentissage.py` : au pas 3,0 (au-dessus du seuil 2/L, la descente
oscille de façon chaotique) la perte finale vaut 2,137 sur le Mac Pro et 2,231 sur le MacBook, parce que les arrondis
diffèrent à chaque itération. Le verdict (« oscille au-dessus du minimum ») et toutes les autres lignes sont identiques.
Le calcul prend environ 3 minutes 20 sur le Mac Pro et 25 secondes sur le MacBook.

La partie B du projet (`projet/wiimote/`) a aussi été relancée sur les deux machines : les mots qui pèsent, le spectre, la
validation à 25 plis et les 47 tests donnent des sorties identiques. Seule la descente au-delà du seuil (pas 20/L et 50/L)
diffère, de façon chaotique, avec le même verdict. Sur le MacBook, le spectre prend 48 secondes.

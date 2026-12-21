# Modélisations mathématiques (R5.Real.12), Mehdi Lafay

Rendu du module de Christophe Guyeux : deux parties séparées, chacune avec son README.

| Dossier | Contenu | README |
|---|---|---|
| `tp/` | mes solutions aux trois TP (un script par séance, avec la sortie obtenue) et trois essais en plus de l'énoncé | [`tp/README.md`](tp/README.md) |
| `projet/` | mon projet : retrouver les produits de mon site Lin & Laine par SVD, sans réseau de neurones, et le comparer à ma solution du projet R5.10 | [`projet/README.md`](projet/README.md) |

## En bref

| Ce qui est mesuré | Résultat |
|---|---|
| TP1, TP2, TP3 | tous les « résultats attendus » des énoncés retrouvés (relevé dans `tp/README.md`) |
| Projet : TF-IDF sans SVD, sur mes 16 questions | 11 en tête, 13 dans le top 5 (mpnet, R5.10 : 12 et 16) |
| Projet : meilleure des 544 configurations, sur les 16 questions | 13 en tête, 14 dans le top 5, **trop flatteur** |
| Projet : même choix, mesuré sur des questions jamais vues (validation croisée, 12 870 coupes) | 11,6 sur 16, contre 12,0 sans aucun réglage et 14,0 pour mpnet |
| Projet : spectre de la matrice du catalogue | presque plat (rapport 2,4) : il faut k = 56 pour 90 % de l'énergie |
| Tests | 19 tests `unittest`, tous verts |
| Lint | Ruff sévère, 0 remarque, aucune exception dans le code |

Question du projet : la SVD suffit-elle à retrouver ce que mon modèle d'embedding retrouvait ? Réponse : non,
et la valeur de k ne se règle pas sur 16 questions sans se tromper. Détail, limites et corrections dans
[`projet/README.md`](projet/README.md).

## Arborescence

```
.
  README.md              ce fichier
  requirements.txt       numpy, scipy, matplotlib, networkx, pillow
  ruff.toml              lint sévère
  tp/                    tp1_matrice_svd.py, tp2_marche_aleatoire.py, tp3_gradient_bifurcation.py, *.sortie.txt, README.md
  projet/                catalogue.py, lsa.py, evaluer.py, validation_croisee.py, analyse.py, produits_lies.py,
                         tests/, resultats/, figures/, data/ (vide, voir ci-dessous), README.md
```

## Lancer

Python 3.10 ou plus.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python tp/tp1_matrice_svd.py
python tp/tp2_marche_aleatoire.py
python tp/tp3_gradient_bifurcation.py

# le projet lit deux fichiers de mon projet R5.10 : à copier dans projet/data/ (non versionnés)
cp /chemin/de/l/archive/data/*.json projet/data/
cd projet
python evaluer.py && python validation_croisee.py && python analyse.py && python produits_lies.py
python -m unittest discover tests -t . -v
```

Aucune clé d'API, aucun téléchargement, aucun réseau : l'image du TP1 est fournie par matplotlib, et les deux
fichiers du projet viennent de mon projet R5.10. Les calculs sont déterministes (graine fixée) ; seuls les
temps affichés au TP1 varient d'une machine à l'autre.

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

Dépôt testé depuis une archive dans un dossier neuf, sur les deux machines : les trois TP, les quatre scripts du
projet et les 19 tests passent. Résultats du projet **identiques** (même balayage de 544 configurations, même
validation croisée, même PageRank). Au TP1, seules les décimales de bruit changent (`1,5e-16` au lieu de `3,0e-16` à
50 itérations ; erreur de l'essai `Vt.T` : 1,4026 au lieu de 1,3993), comme l'énoncé le prévoit pour la photo selon
le décodeur JPEG. Le SVD complet y prend 43 ms contre 146 ms sur le Mac Pro.

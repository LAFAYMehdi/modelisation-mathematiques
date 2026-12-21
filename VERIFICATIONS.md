# Vérifications : lint, tests et machines de test

Détail des vérifications du dépôt. Résumé dans le [README principal](README.md#vérifications).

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
les dix scripts du projet et les tests passent (49 tests à la dernière vérification, voir plus bas). Les sorties du projet sont **identiques** à celles du dépôt (balayage,
validation croisée, PageRank), aux derniers chiffres de bruit près : l'écart du gradient à la régression vaut 3,6e-09 sur
le Mac Pro et 6,1e-09 sur le MacBook, les écarts à scikit-learn 2,0e-15 et 6,7e-15 contre 1,8e-15 et 8,2e-15 (à une autre relance, 8,5e-15 : au 15e chiffre, le MacBook ne donne pas le même résultat d'une exécution à l'autre). Au TP1,
seules les décimales de bruit changent (`1,5e-16` au lieu de `3,0e-16` à 50 itérations ; erreur de l'essai `Vt.T` : 1,4026
au lieu de 1,3993), comme l'énoncé le prévoit selon le décodeur JPEG. Le SVD complet y prend 43 ms contre 146 ms sur
le Mac Pro.

Le seul écart de chiffres visible est dans `analyse_apprentissage.py` : au pas 3,0 (au-dessus du seuil 2/L, la descente
oscille de façon chaotique) la perte finale vaut 2,137 sur le Mac Pro et 2,231 sur le MacBook, parce que les arrondis
diffèrent à chaque itération. Le verdict (« oscille au-dessus du minimum ») et toutes les autres lignes sont identiques.
Le calcul prend environ 3 minutes 20 sur le Mac Pro et 25 secondes sur le MacBook.

La partie B du projet (`projet/wiimote/`) a aussi été relancée sur les deux machines : les mots qui pèsent, le spectre, la
validation à 25 plis et les tests donnent des sorties identiques. Seule la descente au-delà du seuil (pas 20/L et 50/L)
diffère, de façon chaotique, avec le même verdict. Sur le MacBook, le spectre prend 48 secondes.

Dernier contrôle (21/12, après la publication du dépôt) : clone anonyme du dépôt public sur GitHub, environnement neuf (Python 3.12 sur le Mac Pro et sur le MacBook), puis **tous les scripts relancés** : les trois TP, les dix scripts du projet, la partie B (dont la validation à 25 plis) et les carnets. Ruff sans remarque, 49 tests verts. Sur le Mac Pro, toutes les sorties, tous les CSV et toutes les figures sont identiques à ceux du dépôt, aux lignes de temps près. Sur le MacBook, seuls changent les écarts de bruit décrits plus haut et les figures, dont les fichiers PNG ne sont pas identiques octet pour octet (rendu graphique propre à chaque machine). Les 49 tests passent aussi avec Python 3.10 et 3.14 (MacBook).

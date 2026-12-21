# Solutions aux TP

Complète le [README principal](../README.md). Chaque séance existe sous **deux formes** : un script `.py` et un
**carnet Jupyter** `.ipynb` (le format des TP du module), avec le même code. Dans les deux, les exercices sont dans
l'ordre de l'énoncé ; chaque exercice affiche son résultat, et sa conclusion est en commentaire. La sortie obtenue
du script est à côté (`*.sortie.txt`) ; le carnet garde ses sorties dans ses cellules.

| Script | Séance | Exercices | Essai en plus de l'énoncé |
|---|---|---|---|
| `tp1_matrice_svd.py` | Ce qu'une matrice sait faire | 1.1, 2.1, 3.1, 4.1, 5.1, 6.1, 6.2 | oublier la transposée de `Vt` : erreur 1,40 au lieu de 0,19, sans exception |
| `tp2_marche_aleatoire.py` | La marche aléatoire | 1.1, 2.1, 2.2, 3.1, 3.2, 4.1, 5.1, 5.2 | bigrammes sur les descriptions de mon catalogue Lin & Laine : 3,12 bits par caractère contre 4,75 au hasard |
| `tp3_gradient_bifurcation.py` | Dériver, descendre, diverger | 1.1, 2.1, 2.2, 3.1, 3.2, 4.1, 4.2, 5.1, 5.2 | meilleur pas fixe `2/(1+c)` sur la quadratique |

L'essai du TP2 utilise les descriptions de mon catalogue **Lin & Laine**, un site de vente de vêtements que j'ai
construit pour un autre module (R5.10, « Nouvelles bases de données ») : voir « Contexte » dans le
[README principal](../README.md#contexte--ce-que-le-dépôt-cite-dautres-cours-et-de-mes-projets). Le catalogue est dans
`projet/data/` ; sans lui, l'essai est sauté.

### Les carnets

`tp1_matrice_svd.ipynb`, `tp2_marche_aleatoire.ipynb` et `tp3_gradient_bifurcation.ipynb` sont **fabriqués à partir
des scripts** par `convertir_en_carnets.py` : le script est coupé à chaque exercice (une cellule de titre, une cellule
de code), puis exécuté de haut en bas pour enregistrer les sorties. Le code n'est pas réécrit, donc le script et le
carnet ne peuvent pas se contredire. Sous chaque exercice, une cellule « Ce que j'en retiens » donne ma lecture du
résultat (`commentaires_carnets.json`, écrit à partir des sorties). Vérifié : les sorties des carnets sont identiques aux fichiers `*.sortie.txt`,
sauf la ligne de temps du TP1 (1495 ms contre 150 ms selon le jour : seul le temps d'exécution change). Pour les
régénérer : `pip install -r requirements-carnets.txt && python tp/convertir_en_carnets.py` (environ 6 secondes).
Dans le carnet du TP2, la première cellule définit `__file__`, qui n'existe pas dans Jupyter, pour retrouver `projet/data/`.

Ce qui est repris des énoncés et de leurs corrigés, et ce qui est de moi, est détaillé dans [`SOURCES.md`](../SOURCES.md).

Les résultats retombent sur les « résultats attendus » des énoncés, que j'ai relus un par un :

- **TP1.** Rang 512. Énergie 0,9297 (10 premières) et 0,9881 (50 premières). Erreurs d'Eckart-Young identiques
  mesurées et théoriques (0,5185 à k = 1, 0,0267 à k = 200). Seuil k = 276 ; il faut k = 57, 125, 307 pour
  10 %, 5 %, 1 % d'erreur (ratios 0,21, 0,45, 1,11). Rang calculé 150 avec bruit mais décrochement entre la
  3e et la 4e valeur singulière (rapport 10,86). Puissance itérée à 3e-16 dès 10 itérations. Ratio 0,0208.
- **TP2.** Écart 2,53e-04 entre deux départs. Masse 0,857143, 0,741572, 0,203199 avec un puits. `tp` 0,3167
  contre `accueil` 0,2152. 27, 63 et 104 itérations. 195 cases non nulles sur 625, 1228 transitions. 4,6439,
  3,9813 et 2,9321 bits.
- **TP3.** Pas optimaux 4,5e-09 (erreur 2,1e-08) et 6,3e-06 (1,0e-11). Duaux égaux à l'analytique avec `==`.
  `t(2.0) = 0.45464871341284085`. Gradient de Rosenbrock : écart 2,84e-14 puis 0. BFGS : 2,535e-15 en 32
  itérations contre 5,5e-05 en 5000 à pas fixe. Seuil 2/L, `kappa` non monotone (9,98e-10, 7,06e-10, 2,07e-06,
  2,16e-02). Bifurcations à 2, 2,449, 2,57 et 3, divergence dès 3,0001. Lien avec la suite logistique : 2,3e-16
  et 5,6e-16 à η = 1,5 et 2,3, 5,2e-06 à 2,8.

Deux exercices ne collaient pas au premier essai, et c'est ma façon de les faire qui était en cause : au 1.1 du
TP3, ma grille (4 001 points, sur des plages que j'avais choisies trop étroites) trouvait un autre minimum
(h = 1,1e-10, erreur 9,8e-11) que celui de l'énoncé, qui balaie 201 points de 1e-12 à 1e-2 ; au 5.2, je partais de `u = (x0 - 1)/A` alors que l'énoncé prend `u0 = 0,37` puis `x = A·u + 1`. Les
deux sont corrigés. Le premier montre d'ailleurs que le « meilleur pas » dépend de la grille : près du minimum,
l'erreur est bruitée par l'arrondi.

## Essai du TP3 : le meilleur pas fixe

Sur `x²/2 + c·y²/2`, les deux facteurs de contraction sont `1 − η` et `1 − η·c`. Le pire est minimal quand ils
sont opposés : `η* = 2/(1 + c)`, facteur `(c − 1)/(c + 1)`. Mesuré après 200 itérations :

| κ | η* | norme avec η* | norme avec 1,9/L |
|---|---:|---:|---:|
| 10 | 0,1818 | 5,3e-18 | 7,1e-10 |
| 30 | 0,0645 | 2,3e-06 | 2,1e-06 |
| 100 | 0,0198 | 2,6e-02 | 2,2e-02 |

À κ = 10 le gain est énorme. À 30 et 100, il n'y a rien à gagner (la norme avec η* est même un peu *plus
grande*) : les deux pas sont limités par la direction molle, qui avance de `1 − η·μ` par itération (0,935 contre
0,937 par itération), et η* ne gagne que sur la vitesse asymptotique, pas sur 200 itérations avec deux composantes
au départ.

## Lancer

```bash
python tp/tp1_matrice_svd.py
python tp/tp2_marche_aleatoire.py   # l'essai sur Lin & Laine n'a lieu que si projet/data/ est rempli
python tp/tp3_gradient_bifurcation.py
```

Ou ouvrir les carnets (`jupyter lab tp/`), après `pip install -r requirements-carnets.txt jupyterlab`.

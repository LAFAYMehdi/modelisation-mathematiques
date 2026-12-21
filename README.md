# Modélisations mathématiques (R5.Real.12) - Mehdi Lafay

Rendu du module de Christophe Guyeux. Le dépôt contient deux parties séparées.

| Dossier | Contenu |
|---|---|
| `tp/` | mes solutions aux trois TP (un script par TP, avec la sortie obtenue à côté) |
| `projet/` | mon projet personnel : PageRank sur le graphe de liens du site de cours |

## Lancer

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python tp/tp1_matrice_svd.py
python tp/tp2_marche_aleatoire.py
python tp/tp3_gradient_bifurcation.py
python projet/pagerank_site_cours.py
```

Aucune clé d'API ni téléchargement : l'image du TP1 est fournie par matplotlib.

## TP

Chaque script reprend les exercices dans l'ordre, affiche les résultats et laisse en commentaire
la conclusion de l'exercice. Les sorties sont dans les fichiers `*.sortie.txt`.
J'ai vérifié que mes résultats retombent sur les « résultats attendus » des énoncés :

- TP1 : rang 512, énergie 0.9297 et 0.9881, erreurs d'Eckart-Young identiques mesurées et théoriques, seuil k = 276, rang effectif 3 avec bruit, puissance itérée à 1e-16 dès 10 itérations, ratio 0.0208.
- TP2 : écart 2.53e-04 entre deux départs, masse 0.857143 / 0.741572 / 0.203199 avec un puits, PageRank de `tp` 0.3167 contre `accueil` 0.2152, 27 / 63 / 104 itérations selon l'amortissement, 195 cases non nulles sur 625, 4.6439 / 3.9813 / 2.9321 bits.
- TP3 : pas optimaux 4.5e-09 et 6.3e-06, dual égal à la dérivée analytique avec `==`, division ajoutée à `Dual`, BFGS en 32 itérations contre 5000 à pas fixe, seuil 2/L, non-monotonie du conditionnement, bifurcations à 2, 2.449, 2.57 et 3, lien avec la suite logistique.

Un essai en plus au TP1 : écrire `Vt.T` au lieu de `Vt` donne une image de même forme mais une erreur de 1.40 au lieu de 0.19, sans aucune exception.

## Projet : le PageRank du site de cours

**Question.** Parmi les 37 pages du site `cours.gclab.fr` (sur 38 fichiers, une seule n'a aucun lien interne), lesquelles
sont les plus centrales, et le PageRank dit-il autre chose que le simple nombre de liens entrants ?

**Données.** `projet/extraire_liens.py` lit les fichiers `docs/*.md` du dépôt public
`cguyeux/cours` et en tire les liens internes : `projet/liens.csv` (117 liens). Le script principal ne
lit que ce CSV.

**Ce que fait `projet/pagerank_site_cours.py`.**

1. Construit la matrice de transition et calcule le PageRank à la main (itération de la puissance), puis le compare à `networkx.pagerank` : écart maximal 3.9e-11.
2. Traite les pages sans lien sortant (4 sur 37 : les trois pages d'évaluation et le mémento). Si on laisse leur ligne nulle, la masse fuit (la somme du PageRank tombe à 0.72). Je les fais renvoyer vers toutes les pages à égalité, ce qui redonne une somme de 1 et le même résultat que networkx. Le top 8 est le même dans les deux traitements.
3. Mesure la vitesse de convergence pour plusieurs amortissements α et la compare à la théorie : l'erreur décroît comme |λ₂|^k, avec |λ₂| ≤ α.

| α | itérations | pente mesurée | \|λ₂\| (valeurs propres) |
|---|---|---|---|
| 0.85 | 168 | 0.849 | 0.849 |
| 0.95 | 522 | 0.949 | 0.949 |
| 0.99 | 2424 | 0.989 | 0.989 |

   Pour α = 0.5 et 0.7, la pente mesurée (0.441 et 0.667) reste en dessous de |λ₂| (0.499 et 0.699). Je ne l'ai pas élucidé ; je pense que ma fenêtre de mesure est encore dans le régime transitoire pour ces valeurs, mais je ne l'ai pas vérifié. Au début, j'avais d'ailleurs mesuré la pente trop tôt et trouvé 0.777 pour α = 0.85 : il faut attendre la fin du transitoire.

4. Compare le PageRank au nombre de liens entrants : corrélation de rang (Spearman) de 0.636 seulement. Exemple : `ia-predictive/tp1bis-geopandas.md` est 2e au PageRank mais 33e par ses liens entrants. Elle n'a que 2 liens entrants, mais l'un vient de `tp1-pandas.md`, la page la mieux classée, et l'autre de l'index de la section. C'est le même mécanisme que `tp` et `accueil` au TP2 : un lien compte selon l'importance de la page qui le donne et le nombre de liens qu'elle donne.
5. Regarde le spectre de la matrice d'adjacence : rang 33 sur 37, mais 16 valeurs singulières portent 90 % de l'énergie et 26 portent 99 %. Contrairement au bruit du TP1, ce graphe n'a pas de rang effectif très faible : il est trop petit et trop varié.

**Limites.**

- Seuls les liens entre fichiers `.md` sont comptés. Les liens vers des sites extérieurs et les liens écrits en HTML sont ignorés.
- Le menu du site est défini dans `mkdocs.yml`, que je n'ai pas lu : il n'est pas dans le graphe. Le PageRank mesure donc les liens écrits dans les cours, pas le parcours d'un visiteur qui utilise le menu.
- Le graphe est petit (37 pages) : il sert à comprendre la méthode, pas à classer un vrai site.

Figures dans `projet/figures/` : `top_pagerank.png`, `convergence.png`, `spectre.png`.

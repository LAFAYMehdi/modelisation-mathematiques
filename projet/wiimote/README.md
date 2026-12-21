# Partie B : le texte d'une annonce dit-il ce que montrent ses photos ? (2 569 annonces réelles)

Complète le [README du projet](../README.md). Auteur : Mehdi Lafay.

> **Contexte.** La « veille Wiimote » n'est pas un projet de cours : c'est un programme à moi, qui consulte Leboncoin
> et Vinted toutes les 15 minutes et m'envoie une notification sur le téléphone quand une annonce propose une
> **Wii Remote Plus officielle** (la manette Nintendo avec le capteur Motion Plus intégré, par opposition à
> l'ancienne manette qui demande un adaptateur externe) à 15 € ou moins. La plupart des annonces disent seulement
> « Manette Wii » : il lit donc les photos avec un modèle de vision. Ce rendu utilise les annonces qu'il a collectées.
> « Lin & Laine » et « R5.10 » sont expliqués dans le [README principal](../../README.md#contexte--ce-que-le-dépôt-cite-dautres-cours-et-de-mes-projets).

La partie A (catalogue Lin & Laine, 67 produits) est propre mais minuscule. Ici, j'applique les mêmes outils
(TF-IDF, SVD, régression par descente de gradient, nombres duaux) à des **données que j'ai collectées moi-même**.
Depuis quelques jours, un programme à moi (la « veille Wiimote ») cherche sur Leboncoin et Vinted les vraies
**Wii Remote Plus officielles** (Motion Plus intégré) à 15 € ou moins l'unité, et prévient mon téléphone. Il lit
les **photos** des annonces avec un modèle de vision, ce qui coûte du temps et des appels : c'est la partie lente.

**Question : le texte seul (titre et description) prédit-il ce que montrent les photos ? Et combien de lectures de
photos peut-on éviter sans rater de vraie Plus ?**

Réponse en bref : le texte seul est un signal moyen (AUC 0,86). Il permet d'écarter un tiers des annonces sans
lire leurs photos, en gardant 95 % des vraies Plus. **Avec le prix et le site en plus, on en écarte presque deux
tiers (65 %)** (AUC 0,93). La SVD n'apporte rien à la prédiction, comme dans la partie A, mais ici le spectre a une
vraie structure, que le hasard ne reproduit pas.

## En bref

| Ce qui est mesuré | Résultat |
|---|---|
| Données | 2 947 annonces lues sur photos (1 434 Leboncoin, 1 513 Vinted) ; 2 569 gardées sans les 378 « incertain » ; **164 vraies Plus (6,4 %)** ; 2 875 textes distincts |
| Règle à la main (« plus », « motion » ou « inside » dans le titre) | trouve 26 % des vraies Plus, avec 60 % de précision |
| TF-IDF + régression logistique, texte complet | AUC 0,857 ± 0,025 ; écarte 35 % des annonces à rappel 95 % |
| Même chose avec le titre seul | AUC 0,826 ± 0,033 ; écarte 25 % |
| TF-IDF + SVD (rang choisi à l'intérieur des plis) | AUC 0,853 ± 0,026 ; écarte 34 % (le rang choisi est presque toujours le plus grand) |
| **TF-IDF + prix + site** | **AUC 0,930 ± 0,016 ; écarte 65 %** |
| Prix seul | AUC 0,827 (une vraie Plus coûte 25 € en médiane, les autres 11 €) |
| Spectre | 39 valeurs singulières au-dessus du bruit (contre 9 pour le catalogue) ; rang à 90 % de l'énergie 586 contre 698 pour des colonnes mélangées |
| Gradient écrit à la main contre nombres duaux | écart 2,2e-16 |
| Descente de gradient à pas 1/L contre L-BFGS | même minimum, écart de perte 1,9e-07 (2 646 itérations contre 17) |
| Seuil du pas | 2/L est sûr mais **4,3 fois trop prudent** : la descente converge jusqu'à 5/L, pas à 10/L ; prévu : 8,6/L |
| Régression entraînée avec des duaux seulement (8 variables) | gradient dual égal au gradient à la main à 1,4e-16 ; atteint le minimum de L-BFGS (perte 0,162894) à 3/L et 5/L, AUC test 0,854 |
| Étiquettes recoupées avec d'autres lectures | 9 « oui » sur 9 confirmés par un second moteur (Antigravity) ; 4 annonces vérifiées à la main sur 4 concordent ; 1 alerte sur 6 contestée |

(± : écart-type sur 25 plis, 5 répétitions de 5 plis ; ces plis ne sont pas indépendants, ce n'est donc pas un
intervalle de confiance.)

## Pourquoi cette partie relève de ce module (et pas de l'IA prédictive)

Le sujet prévient qu'un projet qui prédit quelque chose avec un modèle tout fait relève de l'IA prédictive, et qu'il devient
recevable ici s'il s'appuie sur l'objet mathématique. Ici, aucun modèle prêt à l'emploi ne prédit : le TF-IDF, la SVD, la perte
logistique, son gradient (écrit à la main, puis par nombres duaux), la descente à pas fixe et sa constante de Lipschitz `L`
sont écrits et mesurés. Les résultats qui comptent sont ceux du module : le spectre contre le hasard, le conditionnement, le
seuil du pas lu sur la courbure, l'écart à la bibliothèque (L-BFGS). La précision de la prédiction vient en second.

## L'étiquette, et ce qu'elle vaut

Chaque annonce a un verdict : « oui », « probable », « incertain » ou « non », rendu par la **lecture de ses
photos** (un modèle de vision, d'abord un petit puis un plus gros en confirmation). Je prends comme vraie Plus
« oui » et « probable » (146 + 18), comme autre « non » (2 405), et j'écarte « incertain » (378) : on ne sait pas.

Ce que ça implique, à dire clairement :
- **L'étiquette est celle d'une machine, pas la mienne.** Je n'ai pas relu les photos une par une. Elle peut se
  tromper, surtout sur « probable ». Mesurer ça demande que je relise un échantillon : pas fait (voir « Limites »).
- **Les annonces sont déjà filtrées.** Ma veille écarte d'avance les annonces sans livraison, hors prix, ou dont le
  titre n'a rien à voir. Les 2 947 annonces sont celles qui sont arrivées jusqu'à la lecture des photos : un
  classement fait sur toutes les annonces de Leboncoin serait plus facile (beaucoup d'annonces n'ont aucun rapport).
- **Le prix est informatif parce que la veille cherche des prix bas par manette.** Les vraies Plus à moins de 15 €
  sont rares ; un lot de plusieurs manettes se vend plus cher. Le prix aide donc ici, mais c'est une propriété de mon
  recueil, pas de Leboncoin en général.

## Principes

1. **Données.** `extraire.py` (qui ne marche que sur ma machine, il lit `~/veille-wiimote/`) transforme les
   annonces en une matrice de comptes de mots et l'écrit dans `donnees_publiques/annonces.npz`. Ce fichier ne
   contient **aucun texte, vendeur, ville ni lien** : seulement des comptes par annonce, le vocabulaire (les mots
   présents dans au moins 3 annonces, ce qui écarte numéros de téléphone et noms propres), le verdict, le prix, le
   site, et un numéro de groupe pour les textes identiques. Les lignes sont mélangées. Tout le reste se relance
   depuis ce fichier.
2. **TF-IDF.** Même formule que la partie A (idf lissé), mais l'idf est calculé sur le jeu d'entraînement de chaque
   pli seulement.
3. **Régression logistique** `perte = moyenne(log(1 + e^s) − y·s) + (λ/2)‖w‖²`, avec `s = x·w + b` ; le gradient est
   écrit à la main (`modeles.py`) et vérifié contre les nombres duaux (`descente.py`) et des différences centrées
   (tests). Pour les validations croisées, la perte est minimisée par L-BFGS (scipy) avec mon gradient : ma descente
   simple à pas fixe demande deux mille itérations de plus ; elle est testée contre L-BFGS (même minimum).
4. **SVD.** Une annonce devient ses `k` coordonnées sur les `k` premiers vecteurs singuliers de la matrice
   d'entraînement ; la régression se fait dans cet espace.
5. **Validation hors échantillon.** 5 plis × 5 répétitions, stratifiés (les vraies Plus réparties à égalité), avec
   les textes identiques toujours du même côté (sur les 2 947 annonces, 72 sont des doublons exacts et 7 groupes de doublons ont des verdicts différents). `λ` et le
   rang `k` sont choisis **à l'intérieur de chaque pli d'entraînement**, par une validation interne à 3 plis : le
   pli de test n'est jamais regardé pour régler quoi que ce soit.
6. **Deux mesures.** L'AUC (probabilité qu'une vraie Plus soit mieux classée qu'une autre annonce) et la **part
   écartée à rappel 95 %** : on place le seuil de façon à garder 95 % des vraies Plus du pli de test, et on compte
   la part des annonces en dessous, celles dont on n'aurait pas lu les photos.

## Résultats détaillés

### Ce que le texte permet

| Modèle | AUC | Part écartée à rappel 95 % |
|---|---:|---:|
| Règle à la main (titre avec « plus », « motion » ou « inside ») | : | ne retient que 3 % des annonces, mais trouve seulement 26 % des vraies Plus |
| TF-IDF, titre seul | 0,826 ± 0,033 | 0,25 ± 0,10 |
| TF-IDF, titre et description | 0,857 ± 0,025 | 0,35 ± 0,11 |
| TF-IDF + SVD à `k` choisi | 0,853 ± 0,026 | 0,34 ± 0,10 |
| TF-IDF + prix + site | **0,930 ± 0,016** | **0,65 ± 0,13** |

- La règle à la main est inutilisable : seulement 26 % des vraies Plus ont un de ces mots dans leur titre (beaucoup
  d'annonces disent « Manette Wii » et rien d'autre, c'est pour cela que la veille lit les photos).
- La description apporte un peu (+0,03 d'AUC).
- **Le prix et le site ajoutent beaucoup** (+0,07 d'AUC, 65 % écartées au lieu de 35 %). Le prix seul fait déjà
  AUC 0,827. Les vraies Plus sont plus souvent sur Leboncoin (9,2 % des annonces) que sur Vinted (3,6 %).
- **Rang `k` choisi : le plus grand** (320 sur 21 plis, 160 sur 4) : la SVD n'aide pas la classification, elle ne fait
  qu'égaler le TF-IDF complet (0,853 contre 0,857), comme la partie A le montrait pour la recherche.

Mots qui pèsent le plus (modèle entraîné sur tout, de la lecture, pas une mesure) : pour « vraie Plus », *inside*,
*rouge*, *motion*, *bleue*, *intégré*, *25e* et *25*, *motionplus*, *mini*, *remote* ; contre : *neuf*, *ni*, *jamais*, *origine*,
*sport*, *telecomando*, *gamecube*, *lot*, *blanc*. Ce sont les mots des vraies annonces de Plus (« Wii MotionPlus inside »,
manettes rouge ou bleue) et ceux des annonces d'accessoires, de lots, ou en italien (`resultats_wiimote/lecture_poids.sortie.txt`).

### Le spectre a une structure (contrairement au catalogue)

`spectre.py`. Sur la matrice TF-IDF (2 569 annonces × 2 296 mots) et sur 20 matrices dont chaque colonne est mélangée :

- **39 valeurs singulières sur les 100 premières dépassent la bande à 95 % du hasard** (la dernière à l'indice 44), contre
  9 pour le catalogue de la partie A. La première vaut 16,0 contre 15,1 au maximum pour le hasard, la deuxième 8,7
  contre 7,3.
- Le rang qui garde 90 % de l'énergie est 586, contre 698 [694 ; 702] pour des colonnes mélangées : il y a moins de
  « dimensions » que dans du bruit, le rang n'est pas celui du hasard.
- **Les thèmes se lisent** : (1) *wii manette nintendo console état accessoire bon jeu* (le fond commun) ; (2) *console salon
  modèle produit type marque cette information* (les annonces à description-type) ; (3) *mando para wii per telecomando con
  accesorio* et (5) *per telecomando e console di in accessori da* (annonces en espagnol et en italien) ; (4) *lot accessoire jeu
  volant sport raquette* (lots et accessoires Wii Sports).
- Malgré cette structure, la SVD n'aide pas à repérer une vraie Plus : les thèmes séparent des genres d'annonces, pas la
  « Plus » de la manette ordinaire, qui est dans les détails (« inside », « Motion Plus »).

### Gradient, nombres duaux et seuil du pas (TP3, sur la vraie perte)

`descente.py` (λ = 0,001).

- **Le gradient écrit à la main coïncide avec celui des nombres duaux** à 2,2e-16 sur 40 annonces et 6 mots (la perte
  duale est écrite avec la classe `Dual`, sans dérivée à la main).
- **Ma descente atteint le minimum** : perte 0,195938, la même que L-BFGS (écart 1,9e-07) ; 2 646 itérations à pas 1/L, contre
  17 pour L-BFGS. Le conditionnement `L/λ` est 270.
- **Seuil du pas.** `L = 0,2701` est une borne valable partout (la sigmoïde a une pente d'au plus 1/4). Mais au minimum
  la courbure réelle n'est que 0,0629 (4,3 fois moins) : les annonces bien classées ont une probabilité proche de 0 ou 1, où
  la sigmoïde est plate. La théorie donne donc un seuil de stabilité au minimum `2/0,0629 = 31,8`, soit **8,6/L**.
  Mesuré (20 000 itérations au plus, perte minimale 0,195938) :

| Pas | Itérations | Perte finale | Verdict |
|---:|---:|---:|---|
| 1/L | 2 646 | 0,195938 | converge |
| 2/L | 1 321 | 0,195938 | converge |
| 3/L | 880 | 0,195938 | converge |
| 5/L | 526 | 0,195938 | converge |
| 10/L | : | 0,218746 | ne converge pas |
| 20/L | : | 1,397100 | ne converge pas |
| 50/L | : | 4,515539 | ne converge pas |

  (Aux pas 20/L et 50/L, la perte finale dépend de la machine, 1,397 et 4,516 sur x86 contre 0,521 et 0,430 sur ARM : au-delà du
  seuil la descente est chaotique. Le verdict est le même.)

  La frontière est donc entre 5/L et 10/L, autour des 8,6/L prévus. Le seuil `2/L` du TP3 est une **garantie**, pas une
  frontière : il est ici 4,3 fois trop prudent, et on gagne un facteur 5 sur le nombre d'itérations en prenant 5/L.
  C'est la même idée que celle du TP3 sur la quadratique (le seuil se lit sur la courbure là où l'on arrive).

### Entraîner avec des duaux seulement

`entrainement_duaux.py`. Le sujet cite comme exemple fort « un mini-système de dérivation automatique par nombres duaux qui
entraîne une régression logistique, avec l'étude du seuil de pas ». Ici le gradient vient **uniquement** de `duaux.py`, une
coordonnée à la fois (un passage par paramètre). Comme les duaux sont lents, le modèle est petit : 6 coordonnées de SVD, le
log du prix et le site (8 variables), entraîné sur 70 % des annonces (1 798, dont 114 vraies Plus) et évalué sur les 30 %
restants (771, dont 50), jamais vus.

| Pas | Perte finale (minimum 0,162894) | Écart | AUC test | Verdict (200 itérations) |
|---:|---:|---:|---:|---|
| 1/L | 0,163054 | 1,6e-04 | 0,855 | encore en route |
| 2/L | 0,162897 | 2,5e-06 | 0,854 | converge |
| 3/L | 0,162894 | 4,7e-08 | 0,854 | converge |
| 5/L | 0,162894 | −1,1e-09 | 0,854 | converge |
| 8/L | 0,166761 | 3,9e-03 | 0,857 | ne converge pas |

Le gradient par duaux coïncide avec celui écrit à la main à 1,4e-16, et la descente atteint le même minimum que L-BFGS
(AUC test 0,854 des deux côtés ; part écartée à rappel 95 % : 0,30 sur ce pli). Ici `L = 0,647` et la frontière se
situe entre 5/L et 8/L, comme dans le grand modèle : 2/L est une garantie, pas la limite. (L'AUC de 0,854 est plus bas que
les 0,930 de la validation à 25 plis parce que ce modèle n'a que 8 variables et que le test est un seul tirage de 50 vraies Plus.)

### Les étiquettes, recoupées avec d'autres lectures

Je n'ai pas relu les photos, mais ma veille garde d'autres lectures des mêmes annonces, faites par un **autre moteur**
(Antigravity) ou **vérifiées à la main** plus tôt. Contrôle croisé, fait avec les fichiers de la veille (non versionnés) :

- **10 annonces que j'avais vérifiées à la main** pour tester la lecture des photos : 5 ont été lues dans la campagne ; sur les 4
  dont la réponse attendue est ferme (2 « oui », dont une seule Plus officielle à 30 €, et 2 « non »), la lecture est d'accord à
  4 sur 4 ; la cinquième, jugée « ? », est lue « non ». Les cinq autres ne sont pas dans la campagne de lecture (écartées avant
  par la veille, par exemple « main propre seulement »).
- **23 annonces relues par Antigravity** : sur les 9 qui ont aussi un verdict dans la campagne, **9 sont « oui » des deux côtés** ;
  2 sont « non » pour Antigravity et « incertain » pour l'autre (pas de contradiction oui/non). Parmi les 6 annonces qui avaient
  déclenché une alerte et qu'Antigravity a relues, 5 sont confirmées « oui » et **1 est contestée (« non »)** : c'est le genre
  de faux positif que je soupçonnais (une manette « 2 en 1 » avec un Motion Plus externe).

Ce sont de petits échantillons, choisis parmi les cas intéressants (surtout des « oui »), pas un tirage au hasard : ils
rassurent sur les « oui » mais ne mesurent pas les « non » à tort. Ils ne remplacent pas la relecture de 50 annonces tirées au sort.

## Lancer

Depuis `projet/`, avec l'environnement du dépôt :

```bash
python -m wiimote.lecture_poids    # quelques secondes : mots qui pèsent, prix, site
python -m wiimote.spectre          # environ 5 minutes : valeurs singulières contre colonnes mélangées
python -m wiimote.descente         # environ 13 minutes : duaux, descente contre L-BFGS, seuil du pas
python -m wiimote.entrainement_duaux   # environ 12 minutes : régression entraînée avec des duaux seulement
python -m wiimote.validation       # environ 25 minutes : 25 plis, tous les modèles
python -m unittest tests.test_wiimote -v
```

(Durées sur le Mac Pro, 20 threads.) `python -m wiimote.extraire` recrée le fichier de données, mais seulement sur ma
machine.

## Fichiers

| Fichier | Rôle |
|---|---|
| `extraire.py` | annonces de ma veille → `donnees_publiques/annonces.npz` (comptes de mots, aucun texte) |
| `donnees.py` | charge le fichier, construit l'étiquette (1 = Plus, 0 = non, −1 = incertain) |
| `modeles.py` | TF-IDF, perte, gradient, courbure `L`, descente, L-BFGS, SVD, AUC, part écartée |
| `validation.py` | 25 plis, choix de `λ` et de `k` à l'intérieur → `resultats_wiimote/validation.csv` |
| `spectre.py` | spectre contre colonnes mélangées, thèmes → `resultats_wiimote/spectre.csv` |
| `descente.py` | gradient contre duaux, descente contre L-BFGS, seuil du pas |
| `entrainement_duaux.py` | régression entraînée avec les duaux seulement, seuil du pas sur ce modèle |
| `lecture_poids.py` | mots qui pèsent, prix et site |
| `../tests/test_wiimote.py` | 12 tests (AUC, part écartée, gradient, duaux, courbure avec biais, plis groupés, données) |
| `../resultats_wiimote/` | sorties `*.sortie.txt` et CSV |

## Ce que j'ai relu et corrigé

- **Mon premier `L` oubliait le biais.** La constante `b` est une colonne de 1 dans la matrice, et j'avais pris la plus
  grande valeur singulière de `X` seule : `L` était dix fois trop petit (0,025 au lieu de 0,27). Avec ce `L`, le « seuil »
  donnait des résultats absurdes (une descente à `1,5/L` qui ne convergeait pas alors que `1/L` si). Trouvé en comparant
  aux résultats attendus, corrigé, un test le fige (`L > 1/4`).
- **Mon premier seuil de pas était lu sur une perte trop courte.** À λ = 0,0001, 3 000 itérations ne suffisent pas à
  converger (conditionnement environ 2 700 avec le bon `L`) : j'ai donc relancé à λ = 0,001 avec 20 000 itérations au plus, et
  ajouté la courbure au minimum, qui explique pourquoi la frontière est bien au-delà de 2/L.

## Limites

- **Étiquettes de machine.** Le verdict vient d'une lecture des photos par un modèle, pas de moi. Je n'ai pas relu d'échantillon
  pour estimer son taux d'erreur. Mon impression, d'après ce que j'ai vu passer dans les alertes, est qu'il se trompe très
  peu : au plus un ou deux faux positifs, par exemple des manettes « 2 en 1 » avec un Motion Plus externe prises pour des
  Plus intégrées. **Ce n'est pas mesuré.** Ce qu'on peut vérifier dans les données : aucune des 3 annonces dont le texte contient
  « 2in1 » n'est étiquetée vraie Plus ; mais 16 des 166 annonces qui disent « compatible » le sont. Reste à faire : relire
  une cinquantaine d'annonces (`Documents/relecture-etiquettes-wiimote.csv`) et compter les désaccords.
- **Annonces déjà filtrées** par ma veille : sur l'ensemble de Leboncoin, le problème est plus facile (beaucoup d'annonces sans
  rapport), donc les 35 % et 65 % écartés ne se transposent pas tels quels. Le prix aide parce que la veille cherche des prix
  bas par manette.
- **Peu de positifs** : 164 vraies Plus, soit environ 33 par pli de test. À rappel 95 %, une seule Plus ratée change le seuil ;
  d'où les écarts-types de 0,10 à 0,13.
- **Plis non indépendants** (5 répétitions du même jeu) : l'écart-type n'est pas un intervalle de confiance.
- Les textes sont ceux de Leboncoin et Vinted, en français, avec de l'italien et de l'espagnol. Mots vides et racine de la
  partie A, sans traitement des langues.
- Reproduction : `extraire.py` ne tourne que sur ma machine (la veille n'est pas dans le dépôt) ; le fichier `annonces.npz` fourni
  contient tout ce que les autres scripts utilisent.

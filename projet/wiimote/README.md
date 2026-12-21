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
| **Étiquettes relues à la main** (100 annonces tirées au hasard : 50 jugées Plus par la machine, 50 jugées non) | **accord 96 sur 98 (98 %)** ; 48 sur 49 des Plus de la machine sont de vraies Plus (intervalle à 95 % [89 % ; 99,6 %]) ; 1 vraie Plus manquée sur 49 « non » ; 2 « incertain » de ma part mis de côté |
| **Audit ciblé de 111 annonces** (les 11 « probable » restants et les 100 « non » les plus suspects, pas un tirage au hasard) | 9 « probable » sur 11 confirmés ; **4 « non » sur 97 que je juge Plus** [1,6 % ; 10,1 %] ; 3 « incertain » ; au moins 5 Plus classées « non » sur 146 « non » tranchés |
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
photos** (un modèle de vision, d'abord un petit puis un plus gros en confirmation). Ce qu'on cherche : une **Wii Remote
Plus officielle Nintendo, dont le module Motion Plus est dans la manette** (mention « Wii MotionPlus INSIDE »). Ce n'est
pas le bloc Motion Plus externe qui se clipse sous une ancienne manette, ni une copie, ni une manette en panne. Je prends comme vraie Plus
« oui » et « probable » (146 + 18), comme autre « non » (2 405), et j'écarte « incertain » (378) : on ne sait pas.

Ce que ça implique, à dire clairement :
- **L'étiquette est celle d'une machine, pas la mienne.** Je n'ai pas relu les 2 947 annonces, mais j'en ai relu
  **100 tirées au hasard** : la machine et moi sommes d'accord sur 96 des 98 où j'ai tranché (voir
  [RESULTATS](RESULTATS.md#ma-relecture-de-100-annonces)). Elle se trompe surtout sur « probable », et un audit de
  111 annonces suspectes ([RESULTATS](RESULTATS.md#mon-audit-ciblé-de-111-annonces)) a trouvé 4 autres Plus classées « non ».
- **Ma règle de validation.** Une annonce est « oui » dès qu'au moins une manette portant la mention « Wii MotionPlus
  INSIDE » est visible sur une photo ou décrite dans l'annonce, peu importe le reste (console, lot, autres manettes).
- **Les annonces sont déjà filtrées.** Ma veille écarte d'avance les annonces sans livraison, hors prix, ou dont le
  titre n'a rien à voir. Les 2 947 annonces sont celles qui sont arrivées jusqu'à la lecture des photos : un
  classement fait sur toutes les annonces de Leboncoin serait plus facile (beaucoup d'annonces n'ont aucun rapport).
- **Le prix est informatif parce que la veille cherche des prix bas par manette.** Les vraies Plus à moins de 15 €
  sont rares ; un lot de plusieurs manettes se vend plus cher. Le prix aide donc ici, mais c'est une propriété de mon
  recueil, pas de Leboncoin en général.

## Principes

1. **Données.** `extraire.py` (qui ne marche que sur ma machine, il lit `~/veille-wiimote/`) transforme les
   annonces en une matrice de comptes de mots et l'écrit dans `donnees_publiques/annonces.npz`. Ce fichier ne
   contient **aucun texte ni lien** : seulement des comptes par annonce, le vocabulaire (les mots présents dans au
   moins 3 annonces, ce qui écarte les numéros de téléphone et la plupart des noms propres), le verdict, le prix, le
   site, et un numéro de groupe pour les textes identiques. Les lignes sont mélangées. Tout le reste se relance
   depuis ce fichier. **Le filtre n'est pas parfait** : quelques mots répétés dans au moins 3 annonces, vraisemblablement
   d'un même vendeur, y restent : des noms de commune (un code postal, « villeneuve », « ascq ») et un pseudo de
   boutique. Je les ai laissés pour ne pas changer les résultats mesurés.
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

Les tableaux, les chiffres et les explications de chaque mesure sont dans [`RESULTATS.md`](RESULTATS.md) :

- [Ce que le texte permet](RESULTATS.md#ce-que-le-texte-permet)
- [Le spectre a une structure (contrairement au catalogue)](RESULTATS.md#le-spectre-a-une-structure-contrairement-au-catalogue)
- [Gradient, nombres duaux et seuil du pas (TP3, sur la vraie perte)](RESULTATS.md#gradient-nombres-duaux-et-seuil-du-pas-tp3-sur-la-vraie-perte)
- [Entraîner avec des duaux seulement](RESULTATS.md#entraîner-avec-des-duaux-seulement)
- [Les étiquettes, recoupées avec d'autres lectures](RESULTATS.md#les-étiquettes-recoupées-avec-dautres-lectures)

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
| `RESULTATS.md` | tableaux et explications de chaque mesure de la partie B |
| `extraire.py` | annonces de ma veille → `donnees_publiques/annonces.npz` (comptes de mots, aucun texte) |
| `donnees.py` | charge le fichier, construit l'étiquette (1 = Plus, 0 = non, −1 = incertain) |
| `modeles.py` | TF-IDF, perte, gradient, courbure `L`, descente, L-BFGS, SVD, AUC, part écartée |
| `validation.py` | 25 plis, choix de `λ` et de `k` à l'intérieur → `resultats_wiimote/validation.csv` |
| `spectre.py` | spectre contre colonnes mélangées, thèmes → `resultats_wiimote/spectre.csv` |
| `descente.py` | gradient contre duaux, descente contre L-BFGS, seuil du pas |
| `entrainement_duaux.py` | régression entraînée avec les duaux seulement, seuil du pas sur ce modèle |
| `lecture_poids.py` | mots qui pèsent, prix et site |
| `relecture.py` | ma relecture de 100 annonces contre la machine → `resultats_wiimote/relecture.sortie.txt` |
| `audit.py` | mon audit ciblé de 111 annonces (photos regardées, temps, raisons d'incertitude) → `resultats_wiimote/audit.sortie.txt` |
| `../tests/test_wiimote.py` | 14 tests (AUC, part écartée, gradient, duaux, courbure avec biais, plis groupés, données, relectures) |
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

- **Étiquettes de machine, relues sur 100 annonces seulement.** Le verdict vient d'une lecture des photos par un modèle.
  Ma relecture (100 annonces, sans voir son verdict) donne 2 désaccords sur 98 : c'est un bon signe, mais l'intervalle à
  95 % reste large (le taux d'erreur peut aller jusqu'à 7 % sur l'ensemble), et surtout, **les « non » sont moins bien
  vérifiés que les « Plus »** : 1 manquée sur 49 laisse la possibilité que quelques dizaines de vraies Plus soient
  classées « non » dans les 2 405. Mon audit des 100 « non » les plus suspects en a trouvé 4 de plus (4 sur 97), mais
  je les ai jugées vite (médiane 2 s, sans agrandir une photo) et sans manette en main : ce sont des désaccords avec la
  machine, pas des erreurs prouvées. Les 3 « incertain » de ce second passage restent de côté. Je ne suis pas une référence parfaite : je
  lis les mêmes photos, et 2 annonces m'ont paru indécidables. Aucune des 3 annonces dont le texte contient « 2in1 »
  n'est étiquetée vraie Plus, et 16 des 166 qui disent « compatible » le sont : ce sont les cas à surveiller.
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

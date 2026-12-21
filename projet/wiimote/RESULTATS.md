# Partie B : résultats détaillés

Détail des mesures de la partie B. Le résumé, le démarrage et les limites sont dans le [README de la partie B](README.md).

## Ce que le texte permet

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

## Le spectre a une structure (contrairement au catalogue)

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

## Gradient, nombres duaux et seuil du pas (TP3, sur la vraie perte)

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

## Entraîner avec des duaux seulement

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

## Ma relecture de 100 annonces

`relecture.py`, données `resultats_wiimote/relecture.csv`.

### Procédé

1. **Tirage.** 100 annonces parmi celles que la machine a lues : 50 qu'elle juge Plus (« oui » ou « probable ») et
   50 qu'elle juge « non », au hasard avec une graine fixe (20261221). Les 50 premières avaient été tirées d'abord
   (20 Plus, 30 non) ; j'ai complété avec 30 Plus et 20 non, puis mélangé l'ordre. Aucune annonce « incertain » de la
   machine n'est dans l'échantillon.
2. **Ce que je vois.** Une page web faite pour l'occasion (hors dépôt) montre une annonce à la fois : les photos, le
   titre, le prix, le site et le début de la description. Ce sont **les mêmes photos que la machine a lues** (2,5 en
   moyenne ; le nombre est identique pour les 100 annonces). La page **ne contient pas le verdict de la machine**.
3. **Question posée.** Est-ce une Wii Remote Plus officielle, avec le module Motion Plus dans la manette (mention
   « Wii MotionPlus INSIDE »), et pas le bloc externe ? Je réponds en glissant la carte : à droite « oui », à gauche
   « non », vers le haut « incertain » (je ne peux pas le voir sur les photos). Je peux agrandir une photo pour lire le
   texte sur la manette et revenir en arrière.
4. **Une seule personne, une seule passe.** Je suis le seul relecteur : on ne mesure donc pas l'accord entre deux
   personnes. Une première passe a été effacée avant toute comparaison, parce que j'ai précisé le critère
   (module intégré, pas le bloc externe) ; seule la seconde est utilisée.
5. **Comparaison.** Un désaccord est « oui » contre « non » ou l'inverse (la machine « probable » compte comme Plus).
   Mes « incertain » sont mis de côté. Les intervalles sont ceux de Wilson à 95 %.
6. **Qui a lu quoi.** Dans l'échantillon, la machine a lu 60 annonces avec le modèle le plus gros et 40 avec le plus
   petit seulement.

| Machine → moi | oui | non | incertain |
|---|---:|---:|---:|
| « oui » (43) | 43 | 0 | 0 |
| « probable » (7) | 5 | 1 | 1 |
| « non » (50) | 1 | 48 | 1 |

| Mesure | Résultat |
|---|---|
| Annonces jugées Plus par la machine et « oui » chez moi | 48 sur 49 = 98,0 % [89,3 % ; 99,6 %] |
| dont machine « oui » | 43 sur 43 = 100 % [91,8 % ; 100 %] |
| dont machine « probable » | 5 sur 6 = 83,3 % [43,6 % ; 97,0 %] |
| Annonces jugées non par la machine et « non » chez moi | 48 sur 49 = 98,0 % [89,3 % ; 99,6 %] |
| Accord global, hors « incertain » | 96 sur 98 = 98,0 % [92,9 % ; 99,4 %] |

(Entre crochets : intervalle de Wilson à 95 %. Mes 2 « incertain » sont mis de côté.)

- **Les « oui » de la machine tiennent** : 43 sur 43. C'est là que mon impression de départ (peu de faux positifs) se
  vérifie.
- **« probable » est moins sûr** : 5 sur 6. Le désaccord est l'annonce « 4 Wiimote » : la machine avait écrit elle-même
  que le bas des manettes était trop flou pour lire la mention. C'est le cas que la catégorie « probable » est faite
  pour signaler.
- **Une vraie Plus a été classée « non »** (« Resident Evil 4 Wii edition ») : la machine a lu la photo d'une manette
  rouge avec son nunchuk, puis l'a écartée parce que la description dit que la manette n'est pas à vendre. Ma relecture
  jugeait la photo : c'est sans doute une différence de question (« est-ce une Plus ? » contre « est-ce une Plus à vendre ? »)
  plus qu'une erreur de lecture.
- **Les « non » sont moins bien vérifiés que les « Plus ».** Un seul « non » sur 49 était une Plus (taux de
  1/49, intervalle [0,4 % ; 10,7 %]) : appliqué aux 2 405 « non » de l'étude, cela laisse entre 9 et 257 vraies Plus
  possiblement manquées, contre 164 trouvées. Le seul cas observé est un cas de définition (manette pas à vendre), mais
  100 annonces ne permettent pas de mesurer finement ce taux.
- **Limites de cette relecture** : l'échantillon est à moitié « Plus » alors que les Plus font 6,4 % des annonces, donc le
  taux « 98 % d'accord » ne se lit pas comme une exactitude sur toutes les annonces ; je lis les mêmes photos que la
  machine (pas de manette en main) ; les 2 « incertain » montrent que certaines annonces ne se tranchent pas sur photo.
  Je n'ai relu aucune annonce que la machine avait classée « incertain ». Le second passage, ci-dessous, cherche les erreurs de la machine là où elles sont le plus probables.

## Mon audit ciblé de 111 annonces

`audit.py`, données `resultats_wiimote/audit.csv`, sortie `resultats_wiimote/audit.sortie.txt`.

La relecture au hasard ci-dessus mesure bien les « Plus » de la machine, mais pas ses « non » : sur 49 « non » relus,
un seul était une Plus, ce qui laisse un intervalle large. J'ai donc fait un **second passage qui cherche les erreurs
au lieu de les mesurer** : ce n'est pas un tirage au hasard.

### Procédé

1. **Choix des 111 annonces**, parmi celles que je n'avais pas déjà relues : les **11 « probable »** qui restaient, et les
   **100 « non » les plus suspects**, c'est-à-dire ceux que le modèle texte + prix + site de la partie B (celui
   de `validation.py`, entraîné et appliqué en validation croisée par plis, donc sans voir l'annonce qu'il note) trouve
   les plus proches d'une vraie Plus. L'ordre est mélangé (graine 1) et la page ne montre pas le verdict de la machine.
2. **Même consigne**, avec la règle de validation précisée ci-dessous. La page a de plus : des raccourcis clavier pour
   défiler les photos, le titre et la description en entier, et, pour un « incertain », le choix d'une raison.
3. **Ce que la page a enregistré pour chaque annonce** (colonnes de `audit.csv`) : nombre de photos de l'annonce et
   lues par la machine, photos que j'ai regardées, temps passé, agrandissements, annulations, raison de l'« incertain »,
   note libre. L'export ne contient ni identifiant d'annonce ni lien.

**Règle de validation.** Une annonce est « oui » dès qu'**au moins une manette portant la mention « Wii MotionPlus
INSIDE » est visible sur une photo ou décrite dans le texte de l'annonce, peu importe le reste** (console, lot, autres
manettes, manette annoncée « pas à vendre »). C'est la question « y a-t-il une vraie Plus dans cette annonce ? », pas
« est-elle à vendre à bon prix ? ». Elle explique le désaccord « Resident Evil 4 » de la relecture au hasard : la
machine, elle, avait écarté la manette parce que la description la disait non vendue.

| Machine → moi | oui | non | incertain |
|---|---:|---:|---:|
| « non » (100) | 4 | 93 | 3 |
| « probable » (11) | 9 | 2 | 0 |

| Mesure | Résultat |
|---|---|
| « non » de la machine que je juge Plus (parmi les 100 plus suspects, hors incertain) | 4 sur 97 = 4,1 % [1,6 % ; 10,1 %] |
| « probable » de la machine que je confirme | 9 sur 11 = 81,8 % [52,3 % ; 94,9 %] |

- **La machine rate des Plus, surtout quand la mention n'est pas lisible ou que la manette n'est pas montrée.** Avec la
  relecture au hasard (1 sur 49), cela fait **au moins 5 vraies Plus classées « non » parmi les 146 « non » que j'ai
  tranchés**. Ces 146 sont les plus suspects plus un tirage au hasard : 4,1 % est donc un ordre de grandeur pour
  les cas difficiles, pas un taux sur les 2 405 « non ».
- **Les 4 « non » que je juge Plus.** Pour trois d'entre elles, la machine écrit ne pas voir la mention : n° 15 (deux
  manettes, rose et blanche, « sans mention sous le logo »), n° 39 (deux manettes blanches, idem) et n° 98 (Wii Mini,
  une manette rouge, une seule photo). **Ma raison est la même pour les trois** : en regardant de plus près après
  coup, je vois un **arc blanc sous le logo « Wii »** d'une des manettes (pour le n° 15, la manette blanche), qui est
  la forme de la mention « Wii MotionPlus INSIDE ». Je lis cette mention, ou je la devine avec une forte probabilité
  quand le texte est trop petit : ce n'est pas toujours du texte lu mot à mot. Je n'ai agrandi aucune photo pendant la
  passe (0,7 à 13 s par annonce) et je n'ai rien vérifié manette en main. Le n° 84 est d'un autre type : le titre dit
  « Wii remote Plus » et la photo montre la boîte « Wii Remote Plus » et une housse, sans manette visible. Ces
  4 annonces sont à lire comme « désaccord avec la machine », pas comme « la machine a tort ».
- **Les 2 « probable » que je classe « non »** : l'un et l'autre n'avaient qu'une photo, où la mention est illisible. Cela
  confirme que « probable » doit se lire comme « à vérifier ».
- **Les 3 « incertain »** (chacun avec ma note). N° 36, « mention illisible » : trois manettes, dont une non
  officielle ; l'autre est officielle mais sa housse n'est pas transparente, donc je ne vois pas la mention, et je
  suppose plutôt qu'elle utilise un module Motion Plus externe branché dessous. N° 73, « pas de manette » : une seule photo, une image générique prise
  sur internet. N° 81, « pas de manette » : une seule photo, aucune manette visible, et ma note est restée incomplète.
  Je les laisse « incertain » : ils ne comptent ni pour ni contre la machine.
- **Le nombre de photos.** Sur les 111 annonces, les désaccords et les incertains sont de 5 sur 43 annonces à 1 photo
  lue par la machine, 2 sur 33 à 2 ou 3 photos, 2 sur 35 à 4 photos ou plus. Les effectifs sont trop petits pour une
  tendance nette, mais dans le même sens que la lecture des 2 947 annonces (plus d'« incertain » avec 1 photo seule ;
  Vinted n'en enregistre qu'une). Le plus utile serait 3 ou 4 photos dont le dos de la manette.
- **Limites.** Ma rapidité : médiane de 2,0 s par annonce, 0 agrandissement sur 111 : les mentions trop petites pour
  se lire à l'écran n'ont pas été cherchées, ce qui rend mes « non » moins fiables que mes « oui ». Une seule personne, les
  mêmes photos que la machine, pas de manette en main. Les 11 « probable » sont tous les « probable » restants, mais les
  100 « non » ne sont qu'une partie des 2 405 : je n'ai pas relu les 2 255 autres.

## Les étiquettes, recoupées avec d'autres lectures

Avant cette relecture, ma veille gardait d'autres lectures des mêmes annonces, faites par un **autre moteur**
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
rassurent sur les « oui » mais ne mesurent pas les « non » à tort. Ils ont été complétés par la relecture de 100 annonces tirées au sort, ci-dessus.

"""Mon audit ciblé de 111 annonces : où la lecture des photos par la machine se trompe-t-elle le plus ?

`resultats_wiimote/audit.csv` contient, pour 111 annonces, le verdict de la machine, le mien (rendu sans
voir le sien) et ce que la page de relecture a enregistré (photos regardées, temps, agrandissements, raison
d'un « incertain », note). Les 111 sont les annonces les plus suspectes parmi celles que je n'avais pas déjà
relues : les 11 « probable » restants et les 100 « non » que le modèle texte + prix + site trouve les plus
proches d'une vraie Plus. Ce n'est donc **pas un tirage au hasard** : cela cherche les erreurs, cela ne les
mesure pas sur tout l'ensemble.

    python -m wiimote.audit
"""
import csv
import statistics
from collections import Counter
from pathlib import Path

from wiimote.relecture import intervalle_wilson

FICHIER = Path(__file__).resolve().parent.parent / "resultats_wiimote" / "audit.csv"
# groupes de nombre de photos lues par la machine : (nom, minimum, maximum)
GROUPES_PHOTOS = (("1 photo", 1, 1), ("2 ou 3 photos", 2, 3), ("4 photos ou plus", 4, 10**6))


def lire():
    with FICHIER.open(encoding="utf8") as source:
        return list(csv.DictReader(source, delimiter=";"))


def ligne(nom, succes, essais):
    bas, haut = intervalle_wilson(succes, essais)
    taux = succes / essais
    return f"{nom} : {succes} sur {essais} = {taux:.1%}, intervalle à 95 % [{bas:.1%} ; {haut:.1%}]"


def desaccord(x):
    """Vrai si la machine et moi disons le contraire (« probable » compte comme Plus), hors incertain."""
    machine_plus = x["verdict_machine"] != "non"
    return x["ma_relecture"] != "incertain" and machine_plus != (x["ma_relecture"] == "oui")


def principal():
    lignes = lire()
    print("verdict machine -> ma relecture")
    croisement = Counter((x["verdict_machine"], x["ma_relecture"]) for x in lignes)
    for (machine, moi), n in sorted(croisement.items()):
        print(f"  {machine:9s} -> {moi:9s} {n}")

    non = [x for x in lignes if x["verdict_machine"] == "non" and x["ma_relecture"] != "incertain"]
    probables = [x for x in lignes if x["verdict_machine"] == "probable"]
    print()
    print(ligne("« non » de la machine que je juge Plus (100 plus suspects, hors incertain)",
                sum(x["ma_relecture"] == "oui" for x in non), len(non)))
    print(ligne("« probable » de la machine que je confirme",
                sum(x["ma_relecture"] == "oui" for x in probables), len(probables)))

    raisons = Counter(x["raison_incertain"] for x in lignes if x["raison_incertain"])
    print()
    print("raisons de mes « incertain » :", dict(raisons))

    print()
    print("selon le nombre de photos lues par la machine : désaccords (oui contre non) et incertains")
    for nom, bas, haut in GROUPES_PHOTOS:
        membres = [x for x in lignes if bas <= int(x["nb_photos_lues_machine"]) <= haut]
        incertains = sum(x["ma_relecture"] == "incertain" for x in membres)
        print(f"  {nom:17s} {len(membres):3d} annonces, {sum(desaccord(x) for x in membres):2d} désaccords, "
              f"{incertains} incertains")

    print()
    temps = [float(x["temps_s"]) for x in lignes]
    print(f"temps passé par annonce : médiane {statistics.median(temps):.1f} s, minimum {min(temps):.1f} s, "
          f"maximum {max(temps):.1f} s ; agrandissements : {sum(int(x['agrandissements']) for x in lignes)}")
    print("annonces où mon verdict contredit la machine :")
    for x in filter(desaccord, lignes):
        print(f"  n°{x['n']:>3s} machine {x['verdict_machine']:9s} moi {x['ma_relecture']:4s} "
              f"photos lues par la machine {x['nb_photos_lues_machine']}, "
              f"regardées par moi {x['nb_photos_regardees']}, {x['temps_s']} s")


if __name__ == "__main__":
    principal()

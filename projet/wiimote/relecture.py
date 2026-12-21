"""Ma relecture à la main de 100 annonces : la lecture des photos par la machine est-elle fiable ?

`resultats_wiimote/relecture.csv` contient, pour 100 annonces tirées au hasard (50 que la machine juge Plus,
50 qu'elle juge « non »), le verdict de la machine et le mien, rendu sans voir le sien. Je cherchais une
Wii Remote Plus officielle dont le module Motion Plus est dans la manette (mention « Wii MotionPlus INSIDE »),
pas le bloc externe. Ce script compte les accords et les désaccords et donne un intervalle de Wilson à 95 %.

    python -m wiimote.relecture
"""
import csv
import math
from collections import Counter
from pathlib import Path

FICHIER = Path(__file__).resolve().parent.parent / "resultats_wiimote" / "relecture.csv"
Z95 = 1.96


def intervalle_wilson(succes, essais, z=Z95):
    """Intervalle de confiance de Wilson pour une proportion (bon même sur de petits effectifs)."""
    p = succes / essais
    denominateur = 1 + z * z / essais
    centre = (p + z * z / (2 * essais)) / denominateur
    demi_largeur = z * math.sqrt(p * (1 - p) / essais + z * z / (4 * essais * essais)) / denominateur
    return max(0.0, centre - demi_largeur), min(1.0, centre + demi_largeur)


def lire():
    with FICHIER.open(encoding="utf8") as source:
        return list(csv.DictReader(source, delimiter=";"))


def ligne(nom, succes, essais):
    bas, haut = intervalle_wilson(succes, essais)
    taux = succes / essais
    return f"{nom} : {succes} sur {essais} = {taux:.1%}, intervalle à 95 % [{bas:.1%} ; {haut:.1%}]"


def principal():
    lignes = lire()
    croisement = Counter((x["verdict_machine"], x["ma_relecture"]) for x in lignes)
    print("verdict machine -> ma relecture")
    for (machine, moi), n in sorted(croisement.items()):
        print(f"  {machine:9s} -> {moi:9s} {n}")
    plus = [x for x in lignes if x["verdict_machine"] in ("oui", "probable")]
    non = [x for x in lignes if x["verdict_machine"] == "non"]
    plus_fermes = [x for x in plus if x["ma_relecture"] != "incertain"]
    non_fermes = [x for x in non if x["ma_relecture"] != "incertain"]
    print()
    print(f"incertain de mon côté : {sum(x['ma_relecture'] == 'incertain' for x in lignes)} (mis de côté)")
    print(ligne("annonces jugées Plus par la machine et oui chez moi",
                sum(x["ma_relecture"] == "oui" for x in plus_fermes), len(plus_fermes)))
    for niveau in ("oui", "probable"):
        groupe = [x for x in plus_fermes if x["verdict_machine"] == niveau]
        succes = sum(x["ma_relecture"] == "oui" for x in groupe)
        print(ligne(f"  dont machine « {niveau} »", succes, len(groupe)))
    print(ligne("annonces jugées non par la machine et non chez moi",
                sum(x["ma_relecture"] == "non" for x in non_fermes), len(non_fermes)))
    accords = sum((x["verdict_machine"] in ("oui", "probable")) == (x["ma_relecture"] == "oui")
                  for x in plus_fermes + non_fermes)
    print(ligne("accord global (hors incertain)", accords, len(plus_fermes) + len(non_fermes)))


if __name__ == "__main__":
    principal()

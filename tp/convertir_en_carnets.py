"""Fabrique les carnets (.ipynb) des TP à partir des scripts, puis les exécute pour y ranger les sorties.

Chaque script est découpé à chaque ligne `print("=== Exercice ...")` : un titre (cellule Markdown) puis
le code de l'exercice (cellule de code), exécuté dans l'ordre comme le script. Rien n'est réécrit : même
code, mêmes sorties. Les fonctions définies juste avant un exercice passent dans la cellule de cet exercice.
Sous chaque exercice, une cellule « Ce que j'en retiens » reprend `commentaires_carnets.json` (écrit à
partir des sorties).

Usage, depuis la racine du dépôt (nécessite requirements-carnets.txt) :
    python tp/convertir_en_carnets.py
"""
import json
import re
from pathlib import Path

import nbformat
from nbclient import NotebookClient

DOSSIER = Path(__file__).resolve().parent
SCRIPTS = ["tp1_matrice_svd", "tp2_marche_aleatoire", "tp3_gradient_bifurcation"]
MARQUEUR = re.compile(r'^print\("(?:\\n)?=== (.+)"\)\s*$')
DELAI_SECONDES = 900
COMMENTAIRES = json.loads((DOSSIER / "commentaires_carnets.json").read_text(encoding="utf8"))


def fin_du_bloc(lignes, debut):
    """Indice de la première ligne après le bloc (def ou class) qui commence en `debut`."""
    i = debut + 1
    while i < len(lignes) and (not lignes[i].strip() or lignes[i][0] in " \t"):
        i += 1
    return i


def deplacer_definitions_finales(blocs):
    """Les def et class qui terminent un bloc passent au début du bloc suivant."""
    for i in range(len(blocs) - 1):
        lignes = blocs[i]["code"]
        debuts = [j for j, ligne in enumerate(lignes) if ligne.startswith(("def ", "class "))]
        while debuts and fin_du_bloc(lignes, debuts[-1]) >= len(lignes):
            j = debuts.pop()
            while j > 0 and lignes[j - 1].startswith("@"):
                j -= 1
            blocs[i + 1]["code"] = lignes[j:] + blocs[i + 1]["code"]
            blocs[i]["code"] = lignes[:j]
            lignes = blocs[i]["code"]
            debuts = [k for k, ligne in enumerate(lignes) if ligne.startswith(("def ", "class "))]
    return blocs


def decouper(source):
    """Liste de blocs {titre, code} : le premier (titre None) contient les imports et les données."""
    lignes = source.splitlines()
    if lignes and lignes[0].startswith('"""'):
        lignes = lignes[1:]
    blocs = [{"titre": None, "code": []}]
    for ligne in lignes:
        trouve = MARQUEUR.match(ligne)
        if trouve:
            blocs.append({"titre": trouve.group(1), "code": []})
        blocs[-1]["code"].append(ligne)
    return deplacer_definitions_finales(blocs)


def ajouter_file(lignes, nom):
    """Jupyter ne définit pas `__file__` : on le définit après les imports (le script importe pathlib)."""
    derniere = max(i for i, ligne in enumerate(lignes) if ligne.startswith(("import ", "from ")))
    ajout = [
        "",
        "# Dans un carnet, `__file__` n'existe pas : on le définit (carnet ouvert dans tp/).",
        f'__file__ = str(pathlib.Path("{nom}.py").resolve())',
    ]
    return [*lignes[: derniere + 1], *ajout, *lignes[derniere + 1 :]]


def construire(nom):
    source = (DOSSIER / f"{nom}.py").read_text(encoding="utf8")
    titre = source.splitlines()[0].strip('"')
    carnet = nbformat.v4.new_notebook()
    carnet.cells.append(nbformat.v4.new_markdown_cell(
        f"# {titre}\n\nCarnet fabriqué à partir de `{nom}.py` par `convertir_en_carnets.py` : même code, "
        "mêmes sorties, découpé par exercice."))
    for numero, bloc in enumerate(decouper(source)):
        if numero == 0 and "__file__" in source:
            bloc["code"] = ajouter_file(bloc["code"], nom)
        if bloc["titre"]:
            carnet.cells.append(nbformat.v4.new_markdown_cell(f"## {bloc['titre']}"))
        code = "\n".join(bloc["code"]).strip("\n")
        if code:
            carnet.cells.append(nbformat.v4.new_code_cell(code))
        for cle, texte in COMMENTAIRES.items():
            script, debut = cle.split("|")
            if script == nom and bloc["titre"] and bloc["titre"].startswith(debut):
                carnet.cells.append(nbformat.v4.new_markdown_cell(f"**Ce que j'en retiens.** {texte}"))
    return carnet


def principal():
    for nom in SCRIPTS:
        carnet = construire(nom)
        NotebookClient(carnet, timeout=DELAI_SECONDES, kernel_name="python3",
                       resources={"metadata": {"path": str(DOSSIER)}}).execute()
        chemin = DOSSIER / f"{nom}.ipynb"
        nbformat.write(carnet, chemin)
        print(f"{chemin.name} : {len(carnet.cells)} cellules")


if __name__ == "__main__":
    principal()

"""Extrait le graphe des liens internes entre les pages du site de cours
(source : docs/ du dépôt https://github.com/cguyeux/cours).
Usage : python projet/extraire_liens.py CHEMIN_VERS_docs projet/liens.csv
"""
import csv
import os
import re
import sys

racine, sortie = sys.argv[1], sys.argv[2]
pages = []
for dossier, _, fichiers in os.walk(racine):
    for nom in fichiers:
        if nom.endswith(".md"):
            pages.append(os.path.relpath(os.path.join(dossier, nom), racine))
pages = set(pages)

lien_md = re.compile(r"\]\(([^)\s]+?\.md)(?:#[^)]*)?\)")
aretes = set()
for page in pages:
    texte = open(os.path.join(racine, page), encoding="utf8").read()
    for cible in lien_md.findall(texte):
        if cible.startswith("http"):
            continue
        chemin = os.path.normpath(os.path.join(os.path.dirname(page), cible))
        if chemin in pages and chemin != page:
            aretes.add((page, chemin))

with open(sortie, "w", newline="", encoding="utf8") as f:
    w = csv.writer(f)
    w.writerow(["depart", "arrivee"])
    for a in sorted(aretes):
        w.writerow(a)
print(len(pages), "pages,", len(aretes), "liens")

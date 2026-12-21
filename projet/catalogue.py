"""Lecture et nettoyage du catalogue Lin & Laine (export brut de l'ancien site).

Les règles reprennent celles de l'importeur de mon projet noté 2 (R5.10) :
références dédoublonnées (la fiche à la `maj` la plus récente gagne), catégories remises
d'équerre, HTML retiré des descriptions, matières séparées. Seul ce qui sert à la recherche
est gardé ici.
"""
import html
import json
import re
from pathlib import Path

CATEGORIES = ["Manteaux", "Pantalons", "Chaussures", "Accessoires", "Robes", "Chemises", "Sport", "Pulls"]
CATEGORIE_PAR_CLE = {c.lower().rstrip("sx"): c for c in CATEGORIES}

DATA = Path(__file__).parent / "data"


def nettoyer_categorie(categorie):
    """'ROBES', 'Robe', ' Accessoires ' -> une des huit catégories."""
    return CATEGORIE_PAR_CLE[categorie.strip().lower().rstrip("sx")]


def nettoyer_description(texte):
    """Retire <br>, &nbsp;, &#39;... laissés par l'ancien site."""
    propre = re.sub(r"<[^>]+>", " ", texte)
    propre = html.unescape(propre).replace(chr(160), " ")
    return re.sub(r"\s+", " ", propre).strip()


def nettoyer_matieres(texte):
    morceaux = re.split(r"\s*[,;/]\s*|\s+et\s+", texte.strip(), flags=re.IGNORECASE)
    return [m.strip().lower() for m in morceaux if m.strip()]


def lire_prix(prix):
    """'89,00 €' -> 89.0 ; un nombre reste un nombre."""
    texte = str(prix).replace("€", "").replace(chr(160), "").replace(" ", "").replace(",", ".")
    return float(texte)


def charger_produits(dossier=DATA):
    """Tous les produits propres (actifs ou non), un par référence."""
    brut = json.loads((Path(dossier) / "catalogue-lin-et-laine.json").read_text(encoding="utf8"))
    gardes = {}
    for fiche in brut["produits"]:
        ref = fiche["ref"].strip()
        if ref not in gardes or fiche["maj"] > gardes[ref]["maj"]:
            gardes[ref] = fiche
    produits = []
    for ref, fiche in sorted(gardes.items()):
        produits.append({
            "ref": ref,
            "nom": fiche["nom"].strip(),
            "categorie": nettoyer_categorie(fiche["categorie"]),
            "description": nettoyer_description(fiche["description"]),
            "matieres": nettoyer_matieres(fiche.get("matieres", "")),
            "tags": [t.strip().lower() for t in fiche.get("tags", [])],
            "prix": lire_prix(fiche["prix"]),
            "en_stock": any(int(v["stock"]) > 0 for v in fiche["variantes"]),
            "actif": bool(fiche["actif"]),
        })
    return produits


def charger_questions(dossier=DATA):
    """Les 16 questions de clients, avec leurs réponses acceptées et les produits retirés."""
    return json.loads((Path(dossier) / "questions-test.json").read_text(encoding="utf8"))


def texte_produit(produit, composition="simple"):
    """Même texte que dans mon projet R5.10 : « simple » (nom, catégorie, description) ou « enrichie »
    (plus les matières et les usages)."""
    texte = f"{produit['nom']}. {produit['categorie']}. {produit['description']}"
    if composition == "enrichie":
        if produit["matieres"]:
            texte += f" Matières : {', '.join(produit['matieres'])}."
        if produit["tags"]:
            texte += f" Usages : {', '.join(produit['tags'])}."
    return texte

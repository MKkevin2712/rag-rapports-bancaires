"""Séance 2 : lire tous les PDF de data/raw, les découper et enregistrer les morceaux.

Lancer : python scripts/preparer_corpus.py                 (les deux découpages)
         python scripts/preparer_corpus.py --decoupage recursif
"""
import argparse
import json
import random

from rag_rapports_bancaires.config import CHEVAUCHEMENT, DECOUPAGES, DOSSIER_PDF, TAILLE, fichier_morceaux
from rag_rapports_bancaires.decoupage import decouper_pages
from rag_rapports_bancaires.lecture import lire_pdf


def preparer(decoupage: str, pages_par_pdf: dict[str, list[dict]]) -> list[dict]:
    tous = []
    for nom, pages in pages_par_pdf.items():
        morceaux = decouper_pages(pages, TAILLE, CHEVAUCHEMENT, methode=decoupage)
        print(f"  {nom} : {len(pages)} pages utiles, {len(morceaux)} morceaux")
        tous.extend(morceaux)

    sortie = fichier_morceaux(decoupage)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    # JSON Lines : un morceau JSON par ligne. On peut relire le fichier ligne par ligne sans tout charger.
    # ensure_ascii=False garde les accents lisibles (« Générale » au lieu de « Générale »)
    with open(sortie, "w", encoding="utf-8") as f:
        for m in tous:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(f"  Total : {len(tous)} morceaux enregistrés dans {sortie.name}")
    return tous


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decoupage", choices=DECOUPAGES, help="un seul découpage (par défaut : les deux)")
    args = parser.parse_args()

    pdfs = sorted(DOSSIER_PDF.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"Aucun PDF trouvé dans {DOSSIER_PDF}")
    # On lit chaque PDF une seule fois, puis on applique chaque découpage
    pages_par_pdf = {chemin.name: lire_pdf(chemin) for chemin in pdfs}

    for decoupage in [args.decoupage] if args.decoupage else DECOUPAGES:
        print(f"Découpage « {decoupage} » :")
        tous = preparer(decoupage, pages_par_pdf)

    # Un morceau au hasard, pour vérifier à l'œil que le texte est propre
    print("\nExemple de morceau :")
    print(random.choice(tous))

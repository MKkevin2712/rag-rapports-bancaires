"""Séance 2 : lire tous les PDF de data/raw, les découper et enregistrer les morceaux.

Lancer : python scripts/preparer_corpus.py
"""
import json
import random
from pathlib import Path

from rag_rapports_bancaires.decoupage import decouper_pages
from rag_rapports_bancaires.lecture import lire_pdf

RACINE = Path(__file__).resolve().parents[1]  # le dossier du projet
DOSSIER_PDF = RACINE / "data" / "raw"
SORTIE = RACINE / "data" / "processed" / "morceaux.jsonl"

TAILLE = 1000  # caractères par morceau (environ 250 à 300 tokens)
CHEVAUCHEMENT = 150


if __name__ == "__main__":
    tous = []
    for chemin in sorted(DOSSIER_PDF.glob("*.pdf")):
        pages = lire_pdf(chemin)
        morceaux = decouper_pages(pages, TAILLE, CHEVAUCHEMENT)
        print(f"{chemin.name} : {len(pages)} pages utiles, {len(morceaux)} morceaux")
        tous.extend(morceaux)

    if not tous:
        raise SystemExit(f"Aucun PDF trouvé dans {DOSSIER_PDF}")

    # JSON Lines : un morceau JSON par ligne. On peut relire le fichier ligne par ligne sans tout charger.
    # ensure_ascii=False garde les accents lisibles (« Générale » au lieu de « Générale »)
    with open(SORTIE, "w", encoding="utf-8") as f:
        for m in tous:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    print(f"Total : {len(tous)} morceaux enregistrés dans {SORTIE}")

    # Un morceau au hasard, pour vérifier à l'œil que le texte est propre
    print("\nExemple de morceau :")
    print(random.choice(tous))

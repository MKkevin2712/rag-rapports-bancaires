"""Séance 3 : calculer les embeddings des morceaux et les ranger dans Chroma.

Prérequis : Ollama lancé et `ollama pull bge-m3`.
Lancer : python scripts/indexer.py                          (les deux découpages)
         python scripts/indexer.py --decoupage caracteres
"""
import argparse
import time

from rag_rapports_bancaires.config import DECOUPAGES, fichier_morceaux
from rag_rapports_bancaires.indexation import base_vectorielle, charger_morceaux, indexer

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decoupage", choices=DECOUPAGES, help="un seul découpage (par défaut : les deux)")
    args = parser.parse_args()

    for decoupage in [args.decoupage] if args.decoupage else DECOUPAGES:
        morceaux = charger_morceaux(fichier_morceaux(decoupage))
        base = base_vectorielle(decoupage)
        debut = time.time()

        def afficher(fait: int, total: int, debut: float = debut, decoupage: str = decoupage) -> None:
            ecoule = time.time() - debut
            print(f"\r  {decoupage} : {fait}/{total} morceaux ({fait / ecoule:.0f}/s)", end="", flush=True)

        ajoutes = indexer(morceaux, base, progression=afficher)
        print(f"\n  {decoupage} : {ajoutes} morceaux ajoutés en {time.time() - debut:.0f} s, "
              f"{base._collection.count()} dans la base")

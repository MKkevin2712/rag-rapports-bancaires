"""Séance 4 : poser une question au système RAG depuis le terminal.

Lancer : python scripts/poser_question.py "Quel est le ratio CET1 de BNP Paribas fin 2025 ?"
         python scripts/poser_question.py "..." --modele mistral:7b --decoupage recursif
"""
import argparse

from rag_rapports_bancaires.config import DECOUPAGE, DECOUPAGES, MODELE_LLM, K
from rag_rapports_bancaires.rag import repondre

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--modele", default=MODELE_LLM)
    parser.add_argument("--decoupage", choices=DECOUPAGES, default=DECOUPAGE)
    parser.add_argument("-k", type=int, default=K, help="nombre d'extraits donnés au LLM")
    args = parser.parse_args()

    r = repondre(args.question, k=args.k, modele=args.modele, decoupage=args.decoupage)

    print(f"\n{r.reponse}\n")
    print(f"Banque détectée : {r.banque or 'aucune (recherche dans les 3 DEU)'}")
    if r.chiffres_non_verifies:
        print(f"⚠ Chiffres absents des extraits : {', '.join(r.chiffres_non_verifies)}")
    print("\nSources citées :")
    for i in r.citations:
        e = r.extraits[i - 1]
        print(f"  [{i}] {e.banque}, {e.fichier}, page {e.page} (similarité {e.similarite:.2f})")
    print("\nExtraits retrouvés :")
    for i, e in enumerate(r.extraits, start=1):
        print(f"  [{i}] {e.banque}, page {e.page}, similarité {e.similarite:.2f}")
    print(f"\n{r.modele} · découpage {r.decoupage} · {r.duree:.1f} s")

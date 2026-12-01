"""Séance 6 : extraire les 5 indicateurs clés des 3 banques et les comparer aux valeurs vérifiées à la main.

Lancer : python scripts/extraire_indicateurs.py                  (résultat dans resultats/indicateurs.csv)
         python scripts/extraire_indicateurs.py --modele mistral:7b
"""
import argparse

import pandas as pd

from rag_rapports_bancaires.config import DOSSIER_RESULTATS, FICHIER_QUESTIONS, MODELE_LLM
from rag_rapports_bancaires.evaluation import charger_questions
from rag_rapports_bancaires.extraction import BANQUES, INDICATEURS, extraire
from rag_rapports_bancaires.nombres import egal

# Les valeurs vérifiées à la main sont dans le jeu d'évaluation : question « bnp_pnb », « sg_cet1 »...
CODES = {"BNP Paribas": "bnp", "Société Générale": "sg", "Crédit Agricole S.A.": "ca"}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modele", default=MODELE_LLM)
    args = parser.parse_args()

    attendu = {q["id"]: q for q in charger_questions(FICHIER_QUESTIONS)}
    lignes = []
    for banque in BANQUES:
        for code in INDICATEURS:
            ind = extraire(banque, code, modele=args.modele)
            ref = attendu[f"{CODES[banque]}_{code}"]
            correct = ind.valeur is not None and egal(ind.valeur, ref["valeur"], ref["unite"])
            lignes.append({**ind.model_dump(), "valeur_attendue": ref["valeur"], "correct": correct})
            statut = "OK " if correct else "ERR"
            print(f"{statut} {banque:22} {ind.indicateur:30} {ind.valeur} {ind.unite or ''} "
                  f"(attendu {ref['valeur']}) page {ind.page} vérifié={ind.verifie}")

    df = pd.DataFrame(lignes)
    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    sortie = DOSSIER_RESULTATS / f"indicateurs_{args.modele.replace(':', '-')}.csv"
    df.to_csv(sortie, index=False, encoding="utf-8-sig")
    print(f"\n{df['correct'].sum()}/{len(df)} valeurs exactes, "
          f"{df['verifie'].sum()}/{len(df)} citations vérifiées -> {sortie.name}")

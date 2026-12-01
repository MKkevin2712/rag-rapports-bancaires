"""Séances 7 et 8 : évaluer le système sur les 30 questions, pour un ou plusieurs couples (modèle, découpage).

Lancer : python scripts/evaluer.py                                   (qwen2.5:7b, découpage caractères)
         python scripts/evaluer.py --tout                            (2 modèles x 2 découpages)
         python scripts/evaluer.py --modele mistral:7b --decoupage recursif

Résultats : resultats/evaluation_<modele>_<decoupage>.csv (détail par question)
            resultats/synthese.csv (un résumé par couple, mis à jour à chaque lancement)
"""
import argparse
import itertools

import pandas as pd

from rag_rapports_bancaires.config import (
    DECOUPAGE,
    DECOUPAGES,
    DOSSIER_RESULTATS,
    FICHIER_QUESTIONS,
    MODELE_LLM,
    MODELES_COMPARES,
)
from rag_rapports_bancaires.evaluation import charger_questions, noter, synthese
from rag_rapports_bancaires.rag import repondre


def evaluer(questions: list[dict], modele: str, decoupage: str) -> pd.DataFrame:
    lignes = []
    for i, q in enumerate(questions, start=1):
        r = repondre(q["question"], modele=modele, decoupage=decoupage)
        ligne = noter(q, r)
        lignes.append(ligne)
        print(f"  {i:2}/{len(questions)} {'OK ' if ligne['exact'] else 'ERR'} {q['id']:22} {r.duree:5.1f} s")
    return pd.DataFrame(lignes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modele", default=MODELE_LLM)
    parser.add_argument("--decoupage", choices=DECOUPAGES, default=DECOUPAGE)
    parser.add_argument("--tout", action="store_true", help="comparer 2 modèles x 2 découpages")
    args = parser.parse_args()

    questions = charger_questions(FICHIER_QUESTIONS)
    couples = (
        list(itertools.product(MODELES_COMPARES, DECOUPAGES)) if args.tout else [(args.modele, args.decoupage)]
    )
    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    fichier_synthese = DOSSIER_RESULTATS / "synthese.csv"
    syntheses = pd.read_csv(fichier_synthese) if fichier_synthese.exists() else pd.DataFrame()

    for modele, decoupage in couples:
        print(f"\n=== {modele} · découpage {decoupage} ===")
        df = evaluer(questions, modele, decoupage)
        df.to_csv(DOSSIER_RESULTATS / f"evaluation_{modele.replace(':', '-')}_{decoupage}.csv",
                  index=False, encoding="utf-8-sig")
        resume = {"modèle": modele, "découpage": decoupage, **synthese(df)}
        for cle, valeur in resume.items():
            print(f"  {cle} : {valeur}")
        if not syntheses.empty:
            syntheses = syntheses[~((syntheses["modèle"] == modele) & (syntheses["découpage"] == decoupage))]
        syntheses = pd.concat([syntheses, pd.DataFrame([resume])], ignore_index=True)
        syntheses.to_csv(fichier_synthese, index=False, encoding="utf-8-sig")

    print("\n" + syntheses.to_string(index=False))

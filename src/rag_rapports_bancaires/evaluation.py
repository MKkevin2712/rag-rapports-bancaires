"""Séance 7 : mesurer la qualité du système sur un jeu de questions vérifiées à la main.

Quatre mesures, calculées automatiquement pour chaque question :
- recherche : au moins un extrait retrouvé contient la bonne réponse (sinon le LLM ne peut pas la trouver) ;
- exactitude : la réponse contient la bonne valeur (ou les bons mots-clés), ou refuse à juste titre ;
- citation : un extrait CITÉ dans la réponse contient la bonne réponse (la source est la bonne) ;
- chiffre non vérifié : la réponse contient un chiffre absent des extraits (hallucination probable).
"""
from pathlib import Path

import pandas as pd
import yaml

from rag_rapports_bancaires.nombres import contient_valeur
from rag_rapports_bancaires.rag import Reponse


def charger_questions(chemin: Path) -> list[dict]:
    with open(chemin, encoding="utf-8") as f:
        return yaml.safe_load(f)


def contient_reponse(texte: str, question: dict) -> bool:
    """Le texte contient-il la réponse attendue à la question ?"""
    if question["type"] == "chiffre":
        valeurs = [{"valeur": question["valeur"], "unite": question.get("unite")}, *question.get("autres_valeurs", [])]
        return any(contient_valeur(texte, v["valeur"], v["unite"]) for v in valeurs)
    if question["type"] == "texte":
        return all(mot.lower() in texte.lower() for mot in question["mots_cles"])
    return False


def noter(question: dict, reponse: Reponse) -> dict:
    """Note une réponse : une ligne du tableau de résultats."""
    hors_corpus = question["type"] == "hors_corpus"
    if hors_corpus:
        recherche_ok = None  # rien à retrouver
        exact = reponse.refus
        citation_ok = None
    else:
        recherche_ok = any(contient_reponse(e.texte, question) for e in reponse.extraits)
        exact = not reponse.refus and contient_reponse(reponse.reponse, question)
        citation_ok = any(contient_reponse(e.texte, question) for e in reponse.sources)

    return {
        "id": question["id"],
        "type": question["type"],
        "question": question["question"],
        "banque_detectee": reponse.banque,
        "recherche_ok": recherche_ok,
        "exact": exact,
        "citation_ok": citation_ok,
        "refus": reponse.refus,
        "chiffres_non_verifies": ", ".join(reponse.chiffres_non_verifies),
        "pages_citees": ", ".join(str(e.page) for e in reponse.sources),
        "duree_s": reponse.duree,
        "reponse": reponse.reponse,
    }


def synthese(resultats: pd.DataFrame) -> dict:
    """Résume un tableau de résultats en quelques pourcentages."""
    repondables = resultats[resultats["type"] != "hors_corpus"]
    hors = resultats[resultats["type"] == "hors_corpus"]
    return {
        "recherche (%)": round(100 * repondables["recherche_ok"].astype(bool).mean(), 1),
        "exactitude questions répondables (%)": round(100 * repondables["exact"].mean(), 1),
        "citations correctes (%)": round(100 * repondables["citation_ok"].astype(bool).mean(), 1),
        "refus corrects hors corpus (%)": round(100 * hors["exact"].mean(), 1) if len(hors) else None,
        "exactitude globale (%)": round(100 * resultats["exact"].mean(), 1),
        "réponses avec chiffre non vérifié": int((resultats["chiffres_non_verifies"] != "").sum()),
        "durée moyenne (s)": round(resultats["duree_s"].mean(), 1),
    }

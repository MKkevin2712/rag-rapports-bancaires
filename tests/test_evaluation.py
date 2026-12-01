"""Tests de la notation des réponses (séance 7) et de l'extraction structurée (séance 6), sans LLM."""
import pandas as pd
import pytest
from pydantic import ValidationError

from rag_rapports_bancaires.config import FICHIER_QUESTIONS
from rag_rapports_bancaires.evaluation import charger_questions, contient_reponse, noter, synthese
from rag_rapports_bancaires.extraction import ValeurLue, citation_presente, normaliser
from rag_rapports_bancaires.rag import REFUS, Reponse
from rag_rapports_bancaires.recherche import Extrait

QUESTION_CET1 = {"id": "bnp_cet1", "type": "chiffre", "question": "CET1 de BNP ?", "valeur": 12.6, "unite": "%"}
QUESTION_HORS = {"id": "hors", "type": "hors_corpus", "question": "PNB de HSBC ?"}


def reponse(texte: str, citations: list[int], refus: bool = False) -> Reponse:
    extraits = [
        Extrait(id="a", banque="BNP Paribas", fichier="bnp.pdf", page=350,
                texte="Le ratio CET1 s'élève à 12,6 %", similarite=0.8),
        Extrait(id="b", banque="BNP Paribas", fichier="bnp.pdf", page=12, texte="Autre sujet", similarite=0.6),
    ]
    return Reponse(question="q", reponse=texte, banque="BNP Paribas", extraits=extraits, citations=citations,
                   chiffres_non_verifies=[], refus=refus, modele="m", decoupage="caracteres", duree=1.0)


def test_bonne_reponse_bien_citee():
    ligne = noter(QUESTION_CET1, reponse("Le ratio CET1 est de 12,6 % [1].", [1]))
    assert ligne["recherche_ok"] and ligne["exact"] and ligne["citation_ok"]


def test_bonne_valeur_mauvaise_source():
    ligne = noter(QUESTION_CET1, reponse("Le ratio CET1 est de 12,6 % [2].", [2]))
    assert ligne["exact"] and not ligne["citation_ok"]


def test_autre_forme_de_reponse_acceptee():
    question = {"id": "ca_cdr", "type": "chiffre", "valeur": 1973, "unite": "M€",
                "autres_valeurs": [{"valeur": 35, "unite": "pb"}]}
    assert contient_reponse("Le coût du risque s'élève à 1 973 M€.", question)
    assert contient_reponse("Le coût du risque sur encours ressort à 35 points de base.", question)
    assert not contient_reponse("Le coût du risque ressort à 39 points de base.", question)


def test_refus_hors_corpus_est_correct():
    assert noter(QUESTION_HORS, reponse(REFUS, [], refus=True))["exact"]
    assert not noter(QUESTION_HORS, reponse("Le PNB de HSBC est de 60 Md$.", []))["exact"]


def test_synthese():
    df = pd.DataFrame([
        noter(QUESTION_CET1, reponse("Le ratio CET1 est de 12,6 % [1].", [1])),
        noter(QUESTION_CET1, reponse(REFUS, [], refus=True)),
        noter(QUESTION_HORS, reponse(REFUS, [], refus=True)),
    ])
    s = synthese(df)
    assert s["exactitude questions répondables (%)"] == 50.0
    assert s["refus corrects hors corpus (%)"] == 100.0


def test_jeu_de_questions_complet():
    questions = charger_questions(FICHIER_QUESTIONS)
    assert len(questions) == 30
    assert len({q["id"] for q in questions}) == 30
    for q in questions:
        assert q["type"] in {"chiffre", "texte", "hors_corpus"}
        if q["type"] == "chiffre":
            assert isinstance(q["valeur"], (int, float)) and q["unite"] in {"M€", "Md€", "%"}


def test_normaliser_milliards():
    assert normaliser(51.2, "Md€", "M€") == (51200.0, "M€")
    assert normaliser(12.6, "%", "%") == (12.6, "%")
    assert normaliser(None, None, "M€") == (None, None)


def test_normaliser_montant_converti_en_euros():
    # Le modèle a écrit 28 079 M€ en euros : on le remet en millions
    assert normaliser(28_079_000_000, "M€", "M€") == (28079.0, "M€")


def test_citation_presente():
    extrait = "(en millions d’euros)\n2023\n2024\n2025\nProduit net bancaire\n25 180\n27 181\n28 079"
    # Cellules d'un tableau recopiées dans un autre ordre : acceptée
    assert citation_presente("Produit net bancaire\n2025\n28 079", extrait)
    # Citation inventée : refusée
    assert not citation_presente("Le PNB atteint 28,1 milliards d'euros", extrait)
    assert not citation_presente("", extrait)


def test_schema_pydantic_refuse_une_unite_inconnue():
    assert ValeurLue(trouve=True, extrait=1, citation="12,6 %", perimetre="groupe", niveau_groupe=True,
                     valeur=12.6, unite="%").valeur == 12.6
    with pytest.raises(ValidationError):
        ValeurLue(trouve=True, valeur=12.6, unite="dollars")

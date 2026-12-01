"""Tests des outils de la chaîne RAG (séances 3 à 5), sans appeler le LLM ni la base vectorielle."""
from rag_rapports_bancaires.rag import REFUS, est_un_refus, extraire_citations, formater_extraits
from rag_rapports_bancaires.recherche import Extrait, IndexLexical, detecter_banque, fusionner, mots


def extrait(page: int, texte: str = "texte", banque: str = "BNP Paribas") -> Extrait:
    return Extrait(id=f"x-p{page}-0", banque=banque, fichier="x.pdf", page=page, texte=texte, similarite=0.8)


def test_detecter_banque():
    assert detecter_banque("Quel est le PNB de BNP Paribas ?") == "BNP Paribas"
    assert detecter_banque("Ratio CET1 de la Societe Generale ?") == "Société Générale"
    assert detecter_banque("Quel est le ratio CET1 de SG ?") == "Société Générale"
    assert detecter_banque("Qui dirige Crédit Agricole S.A. ?") == "Crédit Agricole S.A."
    assert detecter_banque("Quel est le PNB de HSBC ?") is None
    # Deux banques citées : pas de filtre, on cherche partout
    assert detecter_banque("Compare BNP Paribas et la Société Générale") is None


def test_formater_extraits():
    texte = formater_extraits([extrait(8, "PNB : 51 223"), extrait(154, "Coût du risque : 3 350")])
    assert texte == "[1] BNP Paribas, page 8\nPNB : 51 223\n\n[2] BNP Paribas, page 154\nCoût du risque : 3 350"


def test_extraire_citations():
    assert extraire_citations("Le PNB est de 51 223 M€ [2]. Le coût du risque est de 3 350 M€ [1, 2].", 6) == [2, 1]
    # Un numéro qui ne correspond à aucun extrait est ignoré
    assert extraire_citations("Selon [9], ...", 6) == []


def test_mots_pour_bm25():
    # Minuscules, sans accents, sans mots vides ni nom de banque (déjà utilisé comme filtre)
    assert mots("Quel est le coefficient d’exploitation de la Société Générale en 2025 ?") == [
        "coefficient", "exploitation"
    ]


def test_fusion_rrf():
    # « b » est 2e dans les deux classements : il passe devant « a » (1er d'un seul classement)
    assert fusionner([["a", "b", "c"], ["d", "b", "e"]])[0] == "b"
    assert set(fusionner([["a"], ["b"]])) == {"a", "b"}


def test_index_lexical():
    morceaux = [
        {"id": "1", "banque": "BNP Paribas", "texte": "Coefficient d'exploitation : 61,2 %"},
        {"id": "2", "banque": "BNP Paribas", "texte": "Le ratio CET1 s'élève à 12,6 %"},
        {"id": "3", "banque": "Société Générale", "texte": "Coefficient d'exploitation : 63,6 %"},
        {"id": "4", "banque": "Société Générale", "texte": "Effectifs du groupe"},
        # BM25 donne un poids nul à un mot présent dans la moitié des documents : on complète le corpus
        {"id": "5", "banque": "BNP Paribas", "texte": "Gouvernement d'entreprise"},
        {"id": "6", "banque": "BNP Paribas", "texte": "Politique de rémunération"},
        {"id": "7", "banque": "Société Générale", "texte": "Responsabilité sociale et environnementale"},
    ]
    index = IndexLexical(morceaux)
    assert [m["id"] for m in index.chercher("coefficient d'exploitation", n=1, banque="BNP Paribas")] == ["1"]
    assert [m["id"] for m in index.chercher("ratio CET1", n=4)] == ["2"]


def test_est_un_refus():
    assert est_un_refus(REFUS)
    assert est_un_refus("« Je ne trouve pas cette information dans les documents. »")
    assert not est_un_refus("Le ratio CET1 est de 12,6 % [1].")

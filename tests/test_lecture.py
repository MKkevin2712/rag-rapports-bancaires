"""Tests de la lecture des PDF (séance 2)."""
import pymupdf

from rag_rapports_bancaires.lecture import lire_pdf, nettoyer


def test_nettoyer_espaces_et_lignes_vides():
    brut = "  Ratio CET1   :\t13,2 %\n\n\n\nRésultat   net  "
    assert nettoyer(brut) == "Ratio CET1 : 13,2 %\n\nRésultat net"


def test_nettoyer_ligatures():
    # Dans les PDF, « fi », « fl », « ff » sont souvent UN seul caractère spécial (une ligature)
    brut = "Rapport ﬁnancier : ﬂux de trésorerie et coeﬀicient d'exploitation"
    assert nettoyer(brut) == "Rapport financier : flux de trésorerie et coefficient d'exploitation"


def test_lire_pdf(tmp_path):
    # On fabrique un petit PDF de 3 pages : une page de texte, une page vide, une autre page de texte
    chemin = tmp_path / "sg_deu_2025.pdf"
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Le ratio CET1 du Groupe atteint 13,2 % au 31 decembre 2025.")
    doc.new_page()
    doc.new_page().insert_text((72, 72), "Le cout du risque s'eleve a 25 points de base sur l'exercice.")
    doc.save(chemin)
    doc.close()

    pages = lire_pdf(chemin)

    assert [p["page"] for p in pages] == [1, 3]  # la page vide est ignorée, les numéros restent ceux du PDF
    assert pages[0]["banque"] == "Société Générale"
    assert pages[0]["fichier"] == "sg_deu_2025.pdf"
    assert "CET1" in pages[0]["texte"]

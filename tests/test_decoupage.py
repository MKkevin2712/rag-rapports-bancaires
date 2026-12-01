"""Tests du découpage (séance 2). Ils servent de consigne : ton code doit tous les faire passer.

Lancer : python -m pytest
"""
import pytest

from rag_rapports_bancaires.decoupage import decouper, decouper_pages, decouper_recursif

# Un texte de test d'environ 4 000 caractères, dont chaque mot est différent
TEXTE_LONG = " ".join(f"mot{i}" for i in range(600))


def test_texte_vide_aucun_morceau():
    assert decouper("   ") == []


def test_texte_court_un_seul_morceau():
    phrase = "Le ratio CET1 rapporte les fonds propres de base aux actifs pondérés par les risques."
    assert decouper(phrase, taille=1000, chevauchement=150) == [phrase]


def test_aucun_morceau_trop_long():
    morceaux = decouper(TEXTE_LONG, taille=1000, chevauchement=150)
    assert len(morceaux) > 1
    assert all(len(m) <= 1000 for m in morceaux)


def test_deux_morceaux_voisins_se_chevauchent():
    morceaux = decouper(TEXTE_LONG, taille=1000, chevauchement=150)
    for avant, apres in zip(morceaux, morceaux[1:], strict=False):
        assert avant[-150:] == apres[:150]


def test_aucun_caractere_perdu():
    morceaux = decouper(TEXTE_LONG, taille=1000, chevauchement=150)
    # On recolle les morceaux en retirant le chevauchement : on doit retrouver le texte de départ
    recolle = morceaux[0] + "".join(m[150:] for m in morceaux[1:])
    assert recolle == TEXTE_LONG


def test_pas_de_petit_morceau_inutile_a_la_fin():
    # 1 000 caractères avec taille=1000 : un seul morceau, pas un 2e bout déjà contenu dans le 1er
    assert len(decouper("a" * 1000, taille=1000, chevauchement=150)) == 1


def test_chevauchement_trop_grand_refuse():
    with pytest.raises(ValueError):
        decouper("un texte", taille=100, chevauchement=100)


def test_decouper_pages_garde_la_source():
    pages = [
        {"banque": "Société Générale", "fichier": "sg_deu_2025.pdf", "page": 12, "texte": "x" * 1500},
        {"banque": "Société Générale", "fichier": "sg_deu_2025.pdf", "page": 13, "texte": "Page courte mais utile."},
    ]
    morceaux = decouper_pages(pages, taille=1000, chevauchement=150)

    assert len(morceaux) == 3  # 2 morceaux pour la page 12, 1 pour la page 13
    assert [m["page"] for m in morceaux] == [12, 12, 13]
    assert all(m["banque"] == "Société Générale" and m["fichier"] == "sg_deu_2025.pdf" for m in morceaux)
    assert morceaux[0]["id"] == "sg_deu_2025.pdf-p12-0"
    assert morceaux[1]["id"] == "sg_deu_2025.pdf-p12-1"
    assert len({m["id"] for m in morceaux}) == 3  # chaque identifiant est unique


# --- Séance 8 : découpage récursif de LangChain ---------------------------------------------------

def test_recursif_respecte_la_taille():
    morceaux = decouper_recursif(TEXTE_LONG, taille=1000, chevauchement=150)
    assert len(morceaux) > 1
    assert all(len(m) <= 1000 for m in morceaux)


def test_recursif_ne_coupe_pas_les_mots():
    # Le découpage par caractères coupe les mots ; le récursif coupe sur les espaces
    mots = set(TEXTE_LONG.split())
    for morceau in decouper_recursif(TEXTE_LONG, taille=1000, chevauchement=150):
        assert set(morceau.split()) <= mots


def test_recursif_coupe_entre_les_paragraphes():
    paragraphe_1 = "Le ratio CET1 s'établit à 12,6 %. " * 20  # environ 700 caractères
    paragraphe_2 = "Le coût du risque s'élève à 3 350 M€. " * 20
    morceaux = decouper_recursif(paragraphe_1 + "\n\n" + paragraphe_2, taille=1000, chevauchement=150)
    assert morceaux[0] == paragraphe_1.strip()


def test_decouper_pages_methode_recursive():
    pages = [{"banque": "BNP Paribas", "fichier": "bnp_deu_2025.pdf", "page": 8, "texte": TEXTE_LONG}]
    morceaux = decouper_pages(pages, taille=1000, chevauchement=150, methode="recursif")
    assert morceaux[0]["id"] == "bnp_deu_2025.pdf-p8-0"
    assert all(m["page"] == 8 for m in morceaux)

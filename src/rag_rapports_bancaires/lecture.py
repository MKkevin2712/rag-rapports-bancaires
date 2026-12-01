"""Séance 2 : lire le texte d'un PDF page par page."""
import re
import unicodedata
from pathlib import Path

import pymupdf

# Le début du nom de fichier donne la banque : "sg_deu_2025.pdf" -> "sg" -> "Société Générale"
BANQUES = {"bnp": "BNP Paribas", "sg": "Société Générale", "ca": "Crédit Agricole S.A."}


def nettoyer(texte: str) -> str:
    """Nettoie le texte brut extrait d'une page."""
    # Normalisation Unicode NFKC : remplace les caractères « spéciaux » par leur équivalent simple.
    # Ligatures « ﬁ », « ﬂ », « ﬀ » -> « fi », « fl », « ff » ; espaces insécables -> espaces normaux.
    texte = unicodedata.normalize("NFKC", texte)

    # Suites d'espaces ou de tabulations -> un seul espace ([ \t]+ = « un ou plusieurs espaces/tabulations »)
    texte = re.sub(r"[ \t]+", " ", texte)
    # 3 sauts de ligne ou plus -> 2, c'est-à-dire une seule ligne vide (\n{3,} = « au moins 3 sauts de ligne »)
    texte = re.sub(r"\n{3,}", "\n\n", texte)

    return texte.strip()


def lire_pdf(chemin: Path) -> list[dict]:
    """Renvoie la liste des pages utiles du PDF : {"banque", "fichier", "page", "texte"}."""
    code = chemin.stem.split("_")[0]  # "sg_deu_2025" -> "sg"
    banque = BANQUES.get(code, code)
    pages = []

    with pymupdf.open(chemin) as doc:
        # start=1 : on numérote comme le lecteur PDF (la 1re page du fichier est la page 1)
        for numero, page in enumerate(doc, start=1):
            texte = nettoyer(page.get_text())

            # Pages de garde, intercalaires, pages blanches : rien d'utile à chercher dedans
            if len(texte) < 50:
                continue  # on passe directement à la page suivante

            pages.append({"banque": banque, "fichier": chemin.name, "page": numero, "texte": texte})

    return pages

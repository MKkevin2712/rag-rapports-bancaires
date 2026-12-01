"""Séances 2 et 8 : découper le texte des pages en morceaux (« chunks ») pour la recherche.

Deux méthodes sont comparées en séance 8 :
- « caracteres » : découpage naïf tous les `taille` caractères (peut couper un mot ou une phrase) ;
- « recursif » : découpage de LangChain, qui coupe de préférence entre deux paragraphes,
  puis entre deux lignes, puis entre deux phrases, et seulement en dernier recours au milieu d'un mot.
"""
from langchain_text_splitters import RecursiveCharacterTextSplitter


def decouper(texte: str, taille: int = 1000, chevauchement: int = 150) -> list[str]:
    """Découpe un texte en morceaux d'au plus `taille` caractères.

    Deux morceaux qui se suivent partagent `chevauchement` caractères : une phrase coupée
    à la frontière d'un morceau se retrouve entière dans le morceau suivant.
    """
    if chevauchement >= taille:
        raise ValueError("le chevauchement doit être plus petit que la taille")
    texte = texte.strip()
    if not texte:
        return []

    morceaux = []
    pas = taille - chevauchement  # de combien de caractères on avance entre deux morceaux

    # On avance de `pas` caractères à chaque tour : 0, 850, 1700... (avec taille=1000, chevauchement=150)
    for debut in range(0, len(texte), pas):
        morceaux.append(texte[debut : debut + taille])
        # Ce morceau atteint la fin du texte : le suivant serait un petit bout déjà contenu dans celui-ci
        if debut + taille >= len(texte):
            break

    return morceaux


def decouper_recursif(texte: str, taille: int = 1000, chevauchement: int = 150) -> list[str]:
    """Découpe « intelligente » de LangChain : coupe d'abord sur les séparateurs les plus forts."""
    if chevauchement >= taille:
        raise ValueError("le chevauchement doit être plus petit que la taille")
    decoupeur = RecursiveCharacterTextSplitter(
        chunk_size=taille,
        chunk_overlap=chevauchement,
        separators=["\n\n", "\n", ". ", " ", ""],  # du plus fort au plus faible
    )
    return [m for m in decoupeur.split_text(texte.strip()) if m.strip()]


METHODES = {"caracteres": decouper, "recursif": decouper_recursif}


def decouper_pages(
    pages: list[dict], taille: int = 1000, chevauchement: int = 150, methode: str = "caracteres"
) -> list[dict]:
    """Découpe chaque page séparément et garde sa source (banque, fichier, page) sur chaque morceau.

    On ne mélange jamais deux pages dans un même morceau : la citation « page X » reste exacte.
    """
    fonction = METHODES[methode]
    morceaux = []

    for page in pages:
        # enumerate donne le numéro du morceau dans la page (0, 1, 2...) pour fabriquer un identifiant unique
        for i, texte in enumerate(fonction(page["texte"], taille, chevauchement)):
            morceaux.append(
                {
                    "id": f"{page['fichier']}-p{page['page']}-{i}",  # ex. "sg_deu_2025.pdf-p12-0"
                    "banque": page["banque"],
                    "fichier": page["fichier"],
                    "page": page["page"],
                    "texte": texte,
                }
            )

    return morceaux

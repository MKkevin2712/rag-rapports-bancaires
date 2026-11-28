"""Séance 2 : découper le texte des pages en morceaux (« chunks ») pour la recherche."""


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


def decouper_pages(pages: list[dict], taille: int = 1000, chevauchement: int = 150) -> list[dict]:
    """Découpe chaque page séparément et garde sa source (banque, fichier, page) sur chaque morceau.

    On ne mélange jamais deux pages dans un même morceau : la citation « page X » reste exacte.
    """
    morceaux = []

    for page in pages:
        # enumerate donne le numéro du morceau dans la page (0, 1, 2...) pour fabriquer un identifiant unique
        for i, texte in enumerate(decouper(page["texte"], taille, chevauchement)):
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

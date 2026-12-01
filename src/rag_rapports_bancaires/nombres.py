"""Lire les nombres écrits « à la française » dans un texte : « 51 223 », « 12,6 % », « 90,2 Md€ ».

Sert à deux choses :
- vérifier qu'un chiffre donné par le LLM figure bien dans les extraits (séance 5 : hallucinations) ;
- noter automatiquement les réponses du jeu d'évaluation (séance 7).
"""
import re
import unicodedata

# Un nombre : soit des groupes de 3 chiffres séparés par des espaces (« 51 223 »), soit des chiffres collés
# (« 2025 »), éventuellement suivis d'une partie décimale (« ,6 » ou « .6 »).
# Les (?<!...) et (?!...) empêchent de démarrer ou de finir au milieu d'un autre nombre ou d'un mot
# (le « 1 » de « CET1 » ou de « 1er » n'est pas un nombre).
_NOMBRE = re.compile(r"(?<![\w,.])(\d{1,3}(?: \d{3})+|\d+)(?:[,.](\d+))?(?!\w)")
_CITATION = re.compile(r"\[\d+(?:\s*[,;-]\s*\d+)*\]")  # renvois aux extraits : [1], [2, 3]


def nombres(texte: str) -> list[float]:
    """Tous les nombres d'un texte, dans l'ordre (valeurs absolues)."""
    texte = unicodedata.normalize("NFKC", texte)
    resultats = []
    for m in _NOMBRE.finditer(texte):
        entier = m.group(1).replace(" ", "")
        decimales = m.group(2)
        resultats.append(float(f"{entier}.{decimales}") if decimales else float(entier))
    return resultats


def egal(a: float, b: float, unite: str | None = None) -> bool:
    """Deux valeurs sont-elles égales, aux arrondis près ?

    - pourcentages : 0,05 point d'écart au plus (12,6 % = 12,60 %) ;
    - montants : 0,5 % d'écart au plus, en acceptant le passage millions <-> milliards
      (51 223 M€ = 51,2 Md€).
    """
    if unite == "%":
        return abs(a - b) <= 0.05 + 1e-9
    if unite == "pb":  # points de base : entiers
        return abs(a - b) <= 0.5
    if b == 0:
        return a == 0
    return any(abs(c - b) <= 0.005 * abs(b) for c in (a, a * 1000, a / 1000))


def contient_valeur(texte: str, valeur: float, unite: str | None = None) -> bool:
    """Le texte contient-il la valeur attendue (sous une forme ou une autre) ?"""
    return any(egal(n, abs(valeur), unite) for n in nombres(texte))


def chiffres_non_verifies(reponse: str, extraits: list[str]) -> list[str]:
    """Chiffres de la réponse qu'on ne retrouve dans AUCUN extrait : candidats à l'hallucination.

    On ignore les renvois [1], les années (1990 à 2035) et les petits entiers (1 à 10), trop banals.
    """
    reponse = _CITATION.sub(" ", unicodedata.normalize("NFKC", reponse))
    valeurs_extraits = [n for texte in extraits for n in nombres(texte)]
    suspects = []
    for m in _NOMBRE.finditer(reponse):
        brut = m.group(0)
        valeur = nombres(brut)[0]
        if m.group(2) is None and (1990 <= valeur <= 2035 or valeur <= 10):
            continue
        if not any(egal(valeur, v) or egal(v, valeur) for v in valeurs_extraits):
            suspects.append(brut)
    return suspects

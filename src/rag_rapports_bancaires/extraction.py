"""Séance 6 : extraire les indicateurs clés dans un format structuré et vérifié (Pydantic).

Au lieu d'un texte libre, on demande au LLM de remplir un « formulaire » décrit par une classe
Pydantic. Ollama contraint le modèle à produire un JSON qui respecte exactement ce schéma
(sortie structurée). Pydantic valide ensuite les types, et on vérifie que la citation recopiée
par le LLM existe vraiment dans l'extrait.
"""
import re
from functools import lru_cache
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from rag_rapports_bancaires.config import CONTEXTE_TOKENS, MODELE_LLM, OLLAMA_URL, K
from rag_rapports_bancaires.nombres import contient_valeur
from rag_rapports_bancaires.rag import formater_extraits
from rag_rapports_bancaires.recherche import rechercher

BANQUES = ["BNP Paribas", "Société Générale", "Crédit Agricole S.A."]

# nom court -> (libellé, question posée à la recherche, unité attendue). Les questions sont formulées
# comme celles d'un utilisateur : c'est ce qui donne la meilleure recherche (voir l'évaluation).
INDICATEURS = {
    "pnb": ("Produit net bancaire", "Quel est le produit net bancaire du groupe {banque} en 2025 ?", "M€"),
    "resultat_net": ("Résultat net part du Groupe",
                     "Quel est le résultat net part du Groupe de {banque} en 2025 ?", "M€"),
    "cout_du_risque": ("Coût du risque", "À combien s'élève le coût du risque du groupe {banque} en 2025 ?", "M€"),
    "cet1": ("Ratio CET1", "Quel est le ratio CET1 phasé de {banque} au 31 décembre 2025 ?", "%"),
    "coefficient": ("Coefficient d'exploitation", "Quel est le coefficient d'exploitation de {banque} en 2025 ?", "%"),
}


class ValeurLue(BaseModel):
    """Le « formulaire » que le LLM doit remplir pour un indicateur.

    Tous les champs sont obligatoires (ils peuvent valoir null) : le modèle ne peut pas les sauter.
    L'ordre compte : le modèle désigne d'abord l'extrait et recopie la citation, PUIS donne la valeur,
    ce qui l'oblige à s'appuyer sur le texte.
    """

    trouve: bool = Field(description="true seulement si la valeur 2025 figure dans les extraits")
    extrait: int | None = Field(description="numéro de l'extrait qui contient la valeur")
    citation: str | None = Field(
        description="la phrase ou la ligne du TEXTE de l'extrait qui contient la valeur, recopiée mot pour mot"
    )
    perimetre: str | None = Field(
        description="à quoi se rapporte la valeur d'après l'extrait : « groupe » si c'est le total du groupe, "
        "sinon le nom du métier, du pôle, de la filiale ou de l'entité (ex. « Banque de détail en France »)"
    )
    niveau_groupe: bool = Field(description="true si la valeur est celle de l'ensemble du groupe demandé")
    valeur: float | None = Field(description="la valeur 2025 telle qu'écrite dans l'extrait (« 28 079 » -> 28079)")
    unite: Literal["M€", "Md€", "%"] | None = Field(description="l'unité de la valeur dans l'extrait")


class Indicateur(BaseModel):
    """Résultat final, vérifié, pour une banque et un indicateur."""

    banque: str
    indicateur: str
    valeur: float | None
    unite: str | None
    page: int | None
    citation: str | None
    verifie: bool  # la citation existe dans l'extrait ET contient la valeur


CONSIGNE = """Tu extrais un indicateur financier de documents d'enregistrement universels de banques françaises.
Indicateur recherché : {indicateur}, pour {banque}, exercice 2025 (pas 2024).

Règles :
- Prends la valeur de l'ENSEMBLE du groupe (total consolidé), jamais celle d'un métier, d'un pôle, d'une filiale,
  d'un pays ou d'une activité (par exemple « Banque de détail en France » ou « Grandes clientèles »).
- Pour Crédit Agricole S.A., ne prends pas les chiffres du Groupe Crédit Agricole (périmètre plus large).
- Remplis le formulaire uniquement à partir des extraits. Si la valeur 2025 n'y figure pas, mets trouve = false.
- La citation est une phrase ou une ligne du texte de l'extrait, pas son en-tête « [n] banque, page ... ».
- Recopie la valeur exactement comme elle est écrite, sans la convertir : « 28 079 millions d'euros » donne
  valeur = 28079 et unite = "M€" ; « 13,5 % » donne valeur = 13.5 et unite = "%".

Extraits :

{extraits}"""


@lru_cache(maxsize=4)
def _extracteur(modele: str):
    llm = ChatOllama(model=modele, base_url=OLLAMA_URL, temperature=0, num_ctx=CONTEXTE_TOKENS)
    prompt = ChatPromptTemplate.from_messages([("human", CONSIGNE)])
    # with_structured_output : le modèle doit répondre par un JSON conforme à ValeurLue
    return prompt | llm.with_structured_output(ValeurLue, method="json_schema")


def normaliser(valeur: float | None, unite: str | None, unite_attendue: str) -> tuple[float | None, str | None]:
    """Ramène les montants en M€ : 51,2 Md€ -> 51 200 M€.

    Garde-fou : un montant « en M€ » supérieur à 10 millions est en fait en euros (le modèle a converti
    28 079 M€ en 28 079 000 000) ; on le remet en millions.
    """
    if valeur is None:
        return None, unite
    if unite_attendue == "M€":
        if unite == "Md€":
            return round(valeur * 1000, 1), "M€"
        if valeur >= 1e7:
            return round(valeur / 1e6, 1), "M€"
    return valeur, unite or unite_attendue


def _sans_espaces(texte: str) -> str:
    """Minuscules, espaces simples et apostrophes droites (le LLM écrit « ' » là où le PDF a « ’ »)."""
    return " ".join(texte.replace("’", "'").replace("‘", "'").split()).lower().strip(" .,;")


def citation_presente(citation: str, texte: str) -> bool:
    """La citation recopiée par le LLM existe-t-elle dans l'extrait ?

    Dans un tableau, le modèle recopie souvent les cellules dans un autre ordre : on vérifie donc
    que chaque ligne de la citation (de plus de 3 caractères) se trouve dans l'extrait.
    """
    texte = _sans_espaces(texte)
    lignes = [_sans_espaces(ligne) for ligne in re.split(r"[\n|]", citation)]
    lignes = [ligne for ligne in lignes if len(ligne) > 3]
    return bool(lignes) and all(ligne in texte for ligne in lignes)


def extraire(banque: str, indicateur: str, modele: str = MODELE_LLM, k: int = K) -> Indicateur:
    libelle, requete, unite_attendue = INDICATEURS[indicateur]
    extraits = rechercher(requete.format(banque=banque), k=k, banque=banque)
    lu: ValeurLue = _extracteur(modele).invoke(
        {"indicateur": libelle, "banque": banque, "extraits": formater_extraits(extraits)}
    )

    # Une valeur qui ne concerne pas l'ensemble du groupe (un métier, une filiale...) est rejetée :
    # mieux vaut « non trouvé » qu'un chiffre faux
    if not lu.trouve or lu.valeur is None or not lu.niveau_groupe:
        return Indicateur(banque=banque, indicateur=libelle, valeur=None, unite=None,
                          page=None, citation=None, verifie=False)

    source = extraits[lu.extrait - 1] if lu.extrait and 0 < lu.extrait <= len(extraits) else None
    valeur, unite = normaliser(lu.valeur, lu.unite, unite_attendue)
    # Vérification anti-hallucination : la citation doit exister dans l'extrait et contenir la valeur
    verifie = bool(
        source
        and lu.citation
        and citation_presente(lu.citation, source.texte)
        and valeur is not None
        and contient_valeur(lu.citation, valeur, unite)
    )
    return Indicateur(
        banque=banque,
        indicateur=libelle,
        valeur=valeur,
        unite=unite,
        page=source.page if source else None,
        citation=lu.citation,
        verifie=verifie,
    )

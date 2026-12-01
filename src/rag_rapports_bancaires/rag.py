"""Séances 4 et 5 : répondre à une question en citant ses sources, sans inventer.

La chaîne RAG (Retrieval-Augmented Generation) :
1. recherche : retrouver les extraits des DEU les plus proches de la question ;
2. génération : donner ces extraits au LLM avec la consigne de répondre UNIQUEMENT à partir d'eux,
   en citant le numéro de l'extrait après chaque information ([1], [2]...).

Garde-fous contre les hallucinations (séance 5) :
- consigne de refus explicite quand l'information n'est pas dans les extraits ;
- température 0 (réponses stables et reproductibles) ;
- seuil de similarité : si aucun extrait n'est assez proche, on refuse sans même interroger le LLM ;
- vérification après coup : chaque chiffre de la réponse doit figurer dans les extraits.
"""
import re
import time
from functools import lru_cache

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from pydantic import BaseModel

from rag_rapports_bancaires.config import CONTEXTE_TOKENS, DECOUPAGE, MODELE_LLM, OLLAMA_URL, K
from rag_rapports_bancaires.nombres import chiffres_non_verifies
from rag_rapports_bancaires.recherche import Extrait, detecter_banque, rechercher

REFUS = "Je ne trouve pas cette information dans les documents."
# En dessous de ce seuil de similarité, la question est jugée hors sujet. Mesuré sur le jeu d'évaluation :
# toutes les questions qui ont une réponse dépassent 0,66 ; la question sur le football obtient 0,48.
SEUIL_SIMILARITE = 0.55

SYSTEME = """Tu es un analyste financier. Tu réponds à des questions sur les documents d'enregistrement \
universels (DEU) publiés en 2026 par des banques françaises, qui portent sur l'exercice 2025.

Règles à respecter strictement :
1. Réponds UNIQUEMENT à partir des extraits fournis, jamais de mémoire.
2. Après chaque information, cite le numéro de l'extrait entre crochets, par exemple [2].
3. Recopie les chiffres exactement comme dans l'extrait, avec leur unité (M€, Md€, %, points de base).
4. Sauf précision contraire, la question porte sur l'exercice 2025 (et non 2024). Distingue bien \
Crédit Agricole S.A. et le Groupe Crédit Agricole : ce ne sont pas les mêmes chiffres.
5. Si les extraits ne permettent pas de répondre, réponds exactement : « {refus} »
6. Réponds en français, en 3 phrases au maximum."""

HUMAIN = """Extraits :

{extraits}

Question : {question}"""


class Reponse(BaseModel):
    question: str
    reponse: str
    banque: str | None  # banque utilisée pour filtrer la recherche (None = toutes)
    extraits: list[Extrait]  # tous les extraits donnés au LLM
    citations: list[int]  # numéros des extraits cités dans la réponse (1 = premier extrait)
    chiffres_non_verifies: list[str]  # chiffres de la réponse absents des extraits
    refus: bool
    modele: str
    decoupage: str
    duree: float  # secondes

    @property
    def sources(self) -> list[Extrait]:
        """Les extraits effectivement cités."""
        return [self.extraits[i - 1] for i in self.citations if 0 < i <= len(self.extraits)]


def formater_extraits(extraits: list[Extrait]) -> str:
    """Numérote les extraits pour que le LLM puisse les citer : « [1] BNP Paribas, page 8 »."""
    return "\n\n".join(
        f"[{i}] {e.banque}, page {e.page}\n{e.texte}" for i, e in enumerate(extraits, start=1)
    )


def extraire_citations(texte: str, nb_extraits: int) -> list[int]:
    """Numéros d'extraits cités dans la réponse, sans doublon, dans l'ordre d'apparition."""
    numeros = []
    for groupe in re.findall(r"\[([\d\s,;-]+)\]", texte):
        for n in re.findall(r"\d+", groupe):
            n = int(n)
            if 1 <= n <= nb_extraits and n not in numeros:
                numeros.append(n)
    return numeros


def est_un_refus(texte: str) -> bool:
    t = texte.lower()
    return "ne trouve pas cette information" in t or "ne permettent pas de répondre" in t


@lru_cache(maxsize=4)
def _chaine(modele: str):
    """La chaîne LangChain : prompt -> LLM -> texte. Construite une fois par modèle."""
    prompt = ChatPromptTemplate.from_messages([("system", SYSTEME), ("human", HUMAIN)])
    llm = ChatOllama(model=modele, base_url=OLLAMA_URL, temperature=0, num_ctx=CONTEXTE_TOKENS)
    return prompt | llm | StrOutputParser()


def repondre(
    question: str,
    banque: str | None = "auto",
    k: int = K,
    modele: str = MODELE_LLM,
    decoupage: str = DECOUPAGE,
    seuil: float = SEUIL_SIMILARITE,
) -> Reponse:
    """Pose une question au système RAG. banque="auto" : détectée dans la question."""
    debut = time.time()
    if banque == "auto":
        banque = detecter_banque(question)

    extraits = rechercher(question, k=k, banque=banque, decoupage=decoupage)

    # Garde-fou n°1 : rien d'assez proche dans les documents -> refus, sans appeler le LLM
    if not extraits or max(e.similarite for e in extraits) < seuil:
        texte = REFUS
    else:
        texte = _chaine(modele).invoke(
            {"refus": REFUS, "extraits": formater_extraits(extraits), "question": question}
        ).strip()

    refus = est_un_refus(texte)
    citations = [] if refus else extraire_citations(texte, len(extraits))
    # Garde-fou n°2 : chaque chiffre de la réponse doit apparaître dans les extraits
    suspects = [] if refus else chiffres_non_verifies(texte, [e.texte for e in extraits])

    return Reponse(
        question=question,
        reponse=texte,
        banque=banque,
        extraits=extraits,
        citations=citations,
        chiffres_non_verifies=suspects,
        refus=refus,
        modele=modele,
        decoupage=decoupage,
        duree=round(time.time() - debut, 2),
    )

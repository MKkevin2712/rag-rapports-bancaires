"""Séance 3 (et amélioration de la séance 8) : retrouver les morceaux les plus utiles pour une question.

Deux recherches complémentaires :
- sémantique : la question devient un vecteur (bge-m3) et Chroma renvoie les morceaux de sens proche,
  même s'ils n'emploient pas les mêmes mots ;
- lexicale (BM25) : on cherche les morceaux qui contiennent les MOTS de la question. Indispensable pour
  les sigles et termes exacts (« ROTE », « RWA », « coefficient d'exploitation ») que la recherche
  sémantique rate parfois.
Les deux classements sont fusionnés par « Reciprocal Rank Fusion » (RRF) : un morceau bien classé
dans l'une OU l'autre des listes remonte en tête.
"""
import re
import unicodedata
from collections import defaultdict
from functools import lru_cache

import numpy as np
from langchain_chroma import Chroma
from pydantic import BaseModel
from rank_bm25 import BM25Okapi

from rag_rapports_bancaires.config import DECOUPAGE, K, fichier_morceaux
from rag_rapports_bancaires.indexation import base_vectorielle, charger_morceaux, modele_embeddings

# Mots qui permettent de reconnaître la banque visée par une question
MOTS_BANQUES = {
    "BNP Paribas": ["bnp"],
    "Société Générale": ["societe generale", "socgen", "sg"],
    "Crédit Agricole S.A.": ["credit agricole", "casa"],
}

# Mots trop fréquents pour aider la recherche lexicale. Les noms des banques en font partie :
# ils servent déjà à filtrer, et ils sont présents partout dans le document de la banque.
MOTS_VIDES = set(
    "le la les l un une des du de d au aux a et ou en est sont quel quelle quels quelles qui que quoi "
    "dont pour par sur dans avec ce cette ces se sa son ses leur leurs il elle on ne pas plus combien "
    "elle s qu y fin annee exercice 2025 2024 groupe "
    "bnp paribas societe generale sg credit agricole casa".split()
)
N_CANDIDATS = 20  # nombre de morceaux pris dans chaque classement avant la fusion


class Extrait(BaseModel):
    """Un morceau retrouvé par la recherche, avec sa source et sa similarité avec la question."""

    id: str
    banque: str
    fichier: str
    page: int
    texte: str
    similarite: float  # similarité cosinus avec la question, entre 0 et 1 (1 = sens identique)


def _sans_accents(texte: str) -> str:
    texte = unicodedata.normalize("NFKD", texte.lower())
    return "".join(c for c in texte if not unicodedata.combining(c))


def detecter_banque(question: str) -> str | None:
    """Renvoie la banque citée dans la question, ou None si aucune (ou plusieurs) n'est citée."""
    q = _sans_accents(question)
    trouvees = [
        banque
        for banque, mots in MOTS_BANQUES.items()
        if any(re.search(rf"\b{re.escape(mot)}\b", q) for mot in mots)
    ]
    return trouvees[0] if len(trouvees) == 1 else None


def mots(texte: str) -> list[str]:
    """Découpe un texte en mots utiles pour BM25 : minuscules, sans accents, sans mots vides."""
    return [m for m in re.findall(r"\w+", _sans_accents(texte)) if len(m) > 1 and m not in MOTS_VIDES]


def fusionner(classements: list[list[str]], constante: int = 60) -> list[str]:
    """Reciprocal Rank Fusion : chaque identifiant gagne 1 / (60 + rang) dans chaque classement."""
    scores: dict[str, float] = defaultdict(float)
    for classement in classements:
        for rang, identifiant in enumerate(classement, start=1):
            scores[identifiant] += 1 / (constante + rang)
    return sorted(scores, key=lambda i: scores[i], reverse=True)


class IndexLexical:
    """Recherche par mots-clés (BM25) sur tous les morceaux d'un découpage, gardée en mémoire."""

    def __init__(self, morceaux: list[dict]):
        self.morceaux = morceaux
        self.banques = np.array([m["banque"] for m in morceaux])
        self.bm25 = BM25Okapi([mots(m["texte"]) for m in morceaux])

    def chercher(self, question: str, n: int, banque: str | None = None) -> list[dict]:
        scores = self.bm25.get_scores(mots(question))
        if banque:
            scores = np.where(self.banques == banque, scores, -1.0)
        meilleurs = np.argsort(scores)[::-1][:n]
        return [self.morceaux[i] for i in meilleurs if scores[i] > 0]


@lru_cache(maxsize=4)
def _base(decoupage: str) -> Chroma:
    # On n'ouvre chaque base qu'une fois (lru_cache garde le résultat en mémoire)
    return base_vectorielle(decoupage)


@lru_cache(maxsize=4)
def _index_lexical(decoupage: str) -> IndexLexical:
    return IndexLexical(charger_morceaux(fichier_morceaux(decoupage)))


@lru_cache(maxsize=1)
def _embeddings():
    return modele_embeddings()


def _cosinus(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def rechercher(
    question: str,
    k: int = K,
    banque: str | None = None,
    decoupage: str = DECOUPAGE,
    hybride: bool = True,
) -> list[Extrait]:
    """Les `k` morceaux les plus utiles pour la question, éventuellement limités à une banque."""
    base = _base(decoupage)
    vecteur = _embeddings().embed_query(question)
    filtre = {"banque": banque} if banque else None

    # 1. Recherche sémantique
    n = N_CANDIDATS if hybride else k
    semantique = base.similarity_search_by_vector_with_relevance_scores(vecteur, k=n, filter=filtre)
    extraits = {
        doc.id: Extrait(id=doc.id, banque=doc.metadata["banque"], fichier=doc.metadata["fichier"],
                        page=doc.metadata["page"], texte=doc.page_content, similarite=round(1 - distance, 4))
        for doc, distance in semantique
    }
    ordre = [doc.id for doc, _ in semantique]
    if not hybride:
        return [extraits[i] for i in ordre[:k]]

    # 2. Recherche lexicale (BM25), puis fusion des deux classements
    lexical = _index_lexical(decoupage).chercher(question, N_CANDIDATS, banque)
    ordre = fusionner([ordre, [m["id"] for m in lexical]])[:k]

    # 3. Les morceaux trouvés seulement par BM25 : on calcule aussi leur similarité avec la question
    manquants = [i for i in ordre if i not in extraits]
    if manquants:
        trouves = base.get(ids=manquants, include=["embeddings", "documents", "metadatas"])
        for i, texte, meta, emb in zip(trouves["ids"], trouves["documents"], trouves["metadatas"],
                                       trouves["embeddings"], strict=True):
            extraits[i] = Extrait(id=i, banque=meta["banque"], fichier=meta["fichier"], page=meta["page"],
                                  texte=texte, similarite=round(_cosinus(np.array(vecteur), np.array(emb)), 4))
    return [extraits[i] for i in ordre if i in extraits]

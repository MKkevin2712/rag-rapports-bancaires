"""Séance 3 : transformer les morceaux en vecteurs (embeddings) et les ranger dans une base Chroma.

Un embedding est une liste de nombres (ici 1 024) qui résume le SENS d'un texte : deux textes qui
parlent de la même chose ont des vecteurs proches, même s'ils n'emploient pas les mêmes mots
(« ratio CET1 » et « fonds propres de base de catégorie 1 »).
Le modèle d'embeddings (bge-m3, multilingue) tourne en local avec Ollama.
"""
import json
from collections.abc import Callable
from pathlib import Path

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from rag_rapports_bancaires.config import DECOUPAGE, DOSSIER_CHROMA, MODELE_EMBEDDINGS, OLLAMA_URL


def charger_morceaux(chemin: Path) -> list[dict]:
    """Relit un fichier JSON Lines produit par scripts/preparer_corpus.py."""
    with open(chemin, encoding="utf-8") as f:
        return [json.loads(ligne) for ligne in f if ligne.strip()]


def modele_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=MODELE_EMBEDDINGS, base_url=OLLAMA_URL)


def base_vectorielle(decoupage: str = DECOUPAGE) -> Chroma:
    """Ouvre (ou crée) la collection Chroma d'un découpage. Elle est enregistrée sur le disque."""
    return Chroma(
        collection_name=f"morceaux_{decoupage}",
        embedding_function=modele_embeddings(),
        persist_directory=str(DOSSIER_CHROMA),
        # Distance cosinus : on compare la direction des vecteurs (le sens), pas leur longueur
        collection_metadata={"hnsw:space": "cosine"},
    )


def indexer(
    morceaux: list[dict],
    base: Chroma,
    taille_lot: int = 64,
    progression: Callable[[int, int], None] | None = None,
) -> int:
    """Ajoute les morceaux absents de la base, par lots. Renvoie le nombre de morceaux ajoutés.

    Les morceaux déjà présents (même identifiant) sont sautés : on peut relancer après une interruption.
    """
    deja_la = set(base.get(include=[])["ids"])
    a_ajouter = [m for m in morceaux if m["id"] not in deja_la]

    for debut in range(0, len(a_ajouter), taille_lot):
        lot = a_ajouter[debut : debut + taille_lot]
        base.add_texts(
            texts=[m["texte"] for m in lot],
            metadatas=[{"banque": m["banque"], "fichier": m["fichier"], "page": m["page"]} for m in lot],
            ids=[m["id"] for m in lot],
        )
        if progression:
            progression(debut + len(lot), len(a_ajouter))
    return len(a_ajouter)

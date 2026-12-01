"""Réglages communs du projet : chemins et modèles.

Chaque réglage peut être changé par une variable d'environnement (utile dans Docker).
"""
import os
from pathlib import Path

RACINE = Path(os.getenv("RAG_RACINE", Path(__file__).resolve().parents[2]))
DOSSIER_PDF = RACINE / "data" / "raw"
DOSSIER_TRAITE = RACINE / "data" / "processed"
FICHIER_QUESTIONS = RACINE / "data" / "evaluation" / "questions.yaml"
DOSSIER_CHROMA = RACINE / "chroma"
DOSSIER_RESULTATS = RACINE / "resultats"

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
MODELE_EMBEDDINGS = os.getenv("MODELE_EMBEDDINGS", "bge-m3")
MODELE_LLM = os.getenv("MODELE_LLM", "qwen2.5:7b")
MODELES_COMPARES = ["qwen2.5:7b", "mistral:7b"]

# Découpage : 1 000 caractères par morceau (environ 250 à 300 tokens), 150 de chevauchement
TAILLE = 1000
CHEVAUCHEMENT = 150
DECOUPAGES = ["caracteres", "recursif"]
DECOUPAGE = "recursif"  # meilleure configuration de l'évaluation (avec qwen2.5:7b), voir README

# Recherche : nombre d'extraits donnés au LLM (rappel de la recherche hybride : 84 % avec k=6
# en sémantique seule, 96 % avec la recherche hybride et k=8, voir README)
K = 8
# Fenêtre de contexte demandée à Ollama (question + extraits + réponse)
CONTEXTE_TOKENS = 8192


def fichier_morceaux(decoupage: str) -> Path:
    return DOSSIER_TRAITE / f"morceaux_{decoupage}.jsonl"

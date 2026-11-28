# Assistant RAG d'analyse de rapports annuels bancaires

> Projet en construction.

Un assistant qui lit les rapports annuels publics de grandes banques françaises (documents d'enregistrement
universels, rapports Pilier 3) pour :

1. **répondre à des questions en citant ses sources** (document et page) ;
2. **extraire des indicateurs** (PNB, résultat net, coût du risque, ratio CET1, coefficient d'exploitation)
   dans un tableau comparatif.

La qualité des réponses et des extractions est **mesurée** sur un jeu de questions vérifiées à la main.

## Outils

Python 3.12 (uv), LLM local avec Ollama, LangChain, Chroma, Pydantic, Streamlit.

## Données

Les PDF ne sont pas republiés dans ce dépôt : la liste des documents et leurs liens se trouvent dans
[`docs/sources.md`](docs/sources.md).

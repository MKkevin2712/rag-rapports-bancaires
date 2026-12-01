# Assistant RAG d'analyse de rapports annuels bancaires

Un assistant qui lit les **documents d'enregistrement universels 2025** (DEU, 2 734 pages au total) de
**BNP Paribas, Société Générale et Crédit Agricole S.A.** pour :

1. **répondre à des questions en citant ses sources** (banque et page) ;
2. **extraire les indicateurs clés** (PNB, résultat net part du Groupe, coût du risque, ratio CET1,
   coefficient d'exploitation) dans un format structuré et vérifié.

Tout tourne **en local** (LLM et embeddings avec Ollama) : aucun document ni aucune question ne quitte la
machine, une exigence courante en banque. La qualité est **mesurée** sur 30 questions dont la réponse a été
vérifiée à la main dans les PDF.

![Interface : une question, la réponse et sa source citée](docs/apercu.png)

## Résultats

Évaluation sur **30 questions vérifiées à la main** : 25 dont la réponse se trouve dans les documents, et
5 questions **hors corpus** (HSBC, Deutsche Bank, résultats 2026...) auxquelles le système doit refuser de
répondre. Tout a été mesuré sur un PC portable (RTX 5050, 8 Go).

| Modèle | Découpage | Recherche ¹ | Réponses exactes ² | Citations correctes ³ | Refus corrects (hors corpus) | Exactitude globale | Temps moyen |
|---|---|---|---|---|---|---|---|
| qwen2.5:7b | caractères | 96 % | 80 % | 80 % | 100 % | 83,3 % | 6,0 s |
| **qwen2.5:7b** | **récursif** | **96 %** | **84 %** | **84 %** | **100 %** | **86,7 %** | 6,8 s |
| mistral:7b | caractères | 96 % | 84 % | 76 % | 100 % | 86,7 % | 4,7 s |
| mistral:7b | récursif | 96 % | 72 % | 76 % | 100 % | 76,7 % | 5,0 s |

¹ la bonne réponse figure dans les 8 extraits retrouvés ; ² sur les 25 questions répondables ; ³ un extrait
cité dans la réponse contient la bonne réponse. Détail question par question dans [`resultats/`](resultats/).

**Ce qu'il faut retenir**
- **La recherche hybride fait la différence** : la bonne réponse est retrouvée pour 84 % des questions avec la
  recherche sémantique seule (6 extraits), et pour **96 %** avec la recherche hybride BM25 + embeddings
  (8 extraits).
- **Aucune réponse inventée sur les questions pièges** : les 5 questions hors corpus sont refusées dans les
  4 configurations.
- **Meilleure configuration : qwen2.5:7b avec le découpage récursif**, retenue par défaut. L'effet du
  découpage dépend du modèle : il aide qwen (+4 points) mais pénalise Mistral (−12 points). Sur 25 questions,
  ces écarts restent à confirmer avec un jeu plus grand.
- **Les erreurs restantes sont des confusions de périmètre, pas des inventions.** Le modèle cite un chiffre
  qui existe bien dans le document, mais pour un métier (« Banque de détail en France ») ou pour une autre
  entité (le Groupe Crédit Agricole au lieu de Crédit Agricole S.A.). C'est pour cela que la vérification des
  chiffres ne les détecte pas.
- **Extraction structurée des 15 indicateurs** (5 indicateurs × 3 banques) : **11 valeurs exactes sur 15**,
  avec les mêmes causes d'erreur ([`resultats/indicateurs_qwen2.5-7b.csv`](resultats/indicateurs_qwen2.5-7b.csv)).
- Même à température 0, les réponses varient légèrement d'un passage à l'autre (calculs non déterministes sur
  GPU) : une ou deux questions peuvent changer de statut.

**Pistes d'amélioration** : extraire les tableaux avec leur structure (lignes et colonnes) plutôt qu'en texte
brut, ajouter un reranker (modèle qui reclasse les extraits), tester un modèle plus grand, élargir le jeu
d'évaluation.

## Comment ça marche

```mermaid
flowchart LR
    A[3 DEU en PDF<br/>2 734 pages] -->|PyMuPDF + nettoyage| B[Texte page par page]
    B -->|découpage récursif<br/>1 000 caractères| C[14 585 morceaux]
    C -->|embeddings bge-m3| D[(Chroma)]
    C -->|index BM25| E[(Index lexical)]
    Q[Question] --> F{Recherche hybride<br/>fusion RRF}
    D --> F
    E --> F
    F -->|8 extraits numérotés| G[LLM local<br/>qwen2.5:7b]
    G --> H[Réponse + citations]
    H --> V[Vérification des chiffres]
```

1. **Lecture** (`lecture.py`) : PyMuPDF extrait le texte page par page. Le nettoyage normalise l'Unicode
   (NFKC). Sans cela, les ligatures typographiques (« ﬁ » en un seul caractère) rendaient le mot « financier »
   introuvable dans 98 % des cas dans le DEU du Crédit Agricole.
2. **Découpage** (`decoupage.py`) : morceaux de 1 000 caractères avec 150 caractères de chevauchement. Un
   morceau ne mélange jamais deux pages, pour que la citation « page X » reste exacte. Deux méthodes sont
   comparées : découpage naïf par caractères et découpage récursif de LangChain (paragraphes, puis lignes,
   puis phrases).
3. **Indexation** (`indexation.py`) : embeddings multilingues **bge-m3** (1 024 dimensions) calculés en local
   et rangés dans **Chroma** (distance cosinus).
4. **Recherche hybride** (`recherche.py`) : recherche sémantique (Chroma) et recherche par mots-clés
   (**BM25**), fusionnées par **Reciprocal Rank Fusion**. La recherche sémantique seule ratait les sigles et
   les termes exacts (« ROTE », « RWA », « coefficient d'exploitation »). La banque citée dans la question
   sert de filtre.
5. **Génération** (`rag.py`) : chaîne **LangChain** (prompt, puis `ChatOllama`). Le LLM reçoit 8 extraits
   numérotés et doit répondre uniquement à partir d'eux, en citant `[n]` après chaque information.
6. **Garde-fous contre les hallucinations** :
   - consigne de refus explicite (« Je ne trouve pas cette information dans les documents. ») ;
   - température 0, pour des réponses stables et reproductibles ;
   - seuil de similarité (0,55, calibré sur le jeu d'évaluation) : une question hors sujet est refusée
     sans même interroger le LLM ;
   - **vérification après coup** : chaque chiffre de la réponse doit figurer dans les extraits, sinon il est
     signalé.
7. **Extraction structurée** (`extraction.py`) : le LLM remplit un schéma **Pydantic** (sortie structurée
   JSON imposée par Ollama). Il désigne d'abord l'extrait et recopie la citation, puis donne la valeur. On
   vérifie ensuite que la citation existe vraiment dans l'extrait et qu'elle contient la valeur.
8. **Évaluation** (`evaluation.py`) : 30 questions (`data/evaluation/questions.yaml`) :
   - 15 indicateurs clés ;
   - 10 autres questions (ROTE, ratio de levier, RWA, notation, dirigeants...) ;
   - **5 questions hors corpus**, auxquelles le système doit refuser de répondre.

## Lancer le projet

Prérequis : [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com) et une carte graphique
recommandée (tests réalisés sur une RTX 5050 Laptop, 8 Go).

```bash
uv sync
ollama pull qwen2.5:7b && ollama pull mistral:7b && ollama pull bge-m3
```

1. Télécharger les 3 DEU (liens dans [`docs/sources.md`](docs/sources.md)) dans `data/raw/`, sous les noms
   `bnp_deu_2025.pdf`, `sg_deu_2025.pdf` et `ca_deu_2025.pdf`.
2. Construire la base :

```bash
uv run python scripts/preparer_corpus.py      # lecture + 2 découpages (environ 20 s)
uv run python scripts/indexer.py              # embeddings + Chroma (long : environ 1 h sur GPU portable)
```

3. Utiliser :

```bash
uv run python scripts/poser_question.py "Quel est le ratio CET1 de BNP Paribas au 31 décembre 2025 ?"
uv run python scripts/extraire_indicateurs.py # 15 indicateurs -> resultats/indicateurs_*.csv
uv run python scripts/evaluer.py --tout       # 2 modèles x 2 découpages -> resultats/
uv run streamlit run streamlit_app.py         # interface web
```

Avec **Docker** (Ollama reste sur la machine hôte) : `docker compose up --build`, puis ouvrir
http://localhost:8501.

**Tests** : `uv run pytest`. Les tests unitaires n'ont besoin ni d'Ollama ni des PDF. Ils tournent à chaque
push grâce à GitHub Actions, avec `ruff` pour le style.

## Structure

```
src/rag_rapports_bancaires/
  config.py        chemins, modèles, réglages
  lecture.py       PDF -> texte page par page, nettoyage
  decoupage.py     découpage par caractères / récursif (LangChain)
  indexation.py    embeddings bge-m3 + base Chroma
  recherche.py     recherche hybride (sémantique + BM25, fusion RRF), détection de la banque
  rag.py           chaîne RAG LangChain, citations, garde-fous
  nombres.py       lecture des nombres « à la française », vérification des chiffres
  extraction.py    extraction structurée Pydantic + vérification des citations
  evaluation.py    notation automatique des réponses
scripts/           préparation, indexation, questions, extraction, évaluation
streamlit_app.py   interface web
data/evaluation/   30 questions vérifiées à la main
resultats/         résultats de l'évaluation et de l'extraction
tests/             tests unitaires (pytest)
```

## Données

Les PDF ne sont pas republiés dans ce dépôt : la liste des documents et leurs liens se trouvent dans
[`docs/sources.md`](docs/sources.md).

## Auteur

Kevin Moukam Nkameni, étudiant en DU Big Data, Data Science et Analyse des Risques (Université de Montpellier).

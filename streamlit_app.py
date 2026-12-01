"""Séance 9 : interface web du projet.

Lancer : streamlit run streamlit_app.py
Prérequis : Ollama lancé, base Chroma construite (scripts/indexer.py).
"""
from pathlib import Path

import pandas as pd
import streamlit as st

from rag_rapports_bancaires.config import DECOUPAGE, DECOUPAGES, DOSSIER_RESULTATS, MODELES_COMPARES, K
from rag_rapports_bancaires.rag import repondre

st.set_page_config(
    page_title="Analyse des rapports bancaires",
    page_icon=":material/account_balance:",
    layout="wide",
)

CHOIX_BANQUES = {
    "Détection automatique": "auto",
    "BNP Paribas": "BNP Paribas",
    "Société Générale": "Société Générale",
    "Crédit Agricole S.A.": "Crédit Agricole S.A.",
    "Les trois banques": None,
}
LIBELLES_DECOUPAGE = {"caracteres": "Par caractères", "recursif": "Récursif (LangChain)"}


def en_minuscule(texte: str) -> str:
    """Première lettre en minuscule seulement : « Récursif (LangChain) » -> « récursif (LangChain) »."""
    return texte[:1].lower() + texte[1:]


@st.cache_data(ttl=300)
def lire_csv(chemin: str, modifie_le: float) -> pd.DataFrame:
    # `modifie_le` fait partie de la clé du cache : un fichier régénéré est relu
    return pd.read_csv(chemin)


def charger(chemin: Path) -> pd.DataFrame | None:
    return lire_csv(str(chemin), chemin.stat().st_mtime) if chemin.exists() else None


def format_fr(valeur: float, unite: str) -> str:
    """51223.0, "M€" -> « 51 223 M€ » ; 12.6, "%" -> « 12,6 % »."""
    if pd.isna(valeur):
        return "non trouvé"
    texte = f"{valeur:,.0f}" if unite == "M€" else f"{valeur:,.1f}"
    return texte.replace(",", " ").replace(".", ",") + f" {unite}"


# --- Réglages ---------------------------------------------------------------------------------
with st.sidebar:
    st.header("Réglages")
    modele = st.selectbox("Modèle de langage", MODELES_COMPARES)
    decoupage = st.segmented_control(
        "Découpage des documents", DECOUPAGES, default=DECOUPAGE, required=True,
        format_func=lambda d: LIBELLES_DECOUPAGE[d],
    )
    k = st.slider("Extraits donnés au modèle", min_value=2, max_value=10, value=K)
    st.caption(
        "Tout tourne en local avec Ollama : aucun document ni aucune question ne quitte la machine."
    )

st.title("Assistant d'analyse des rapports bancaires")
st.caption(
    "Questions-réponses sourcées sur les documents d'enregistrement universels 2025 "
    "de BNP Paribas, Société Générale et Crédit Agricole S.A."
)

onglet_questions, onglet_indicateurs, onglet_evaluation = st.tabs(
    [":material/chat: Questions", ":material/table_chart: Indicateurs", ":material/analytics: Évaluation"]
)

# --- Questions ---------------------------------------------------------------------------------
with onglet_questions:
    with st.form("formulaire_question"):
        question = st.text_input(
            "Votre question", placeholder="Quel est le ratio CET1 de BNP Paribas au 31 décembre 2025 ?"
        )
        banque = st.selectbox("Banque", list(CHOIX_BANQUES))
        envoye = st.form_submit_button("Poser la question", icon=":material/send:", type="primary")

    if envoye and question.strip():
        with st.spinner("Recherche des extraits et rédaction de la réponse..."):
            st.session_state.reponse = repondre(
                question, banque=CHOIX_BANQUES[banque], k=k, modele=modele, decoupage=decoupage
            )

    r = st.session_state.get("reponse")
    if r is not None:
        if r.refus:
            st.info(r.reponse, icon=":material/search_off:", title="Information introuvable")
        else:
            with st.container(border=True):
                st.markdown(r.reponse)
        if r.chiffres_non_verifies:
            st.warning(
                f"Ces chiffres n'apparaissent dans aucun extrait : {', '.join(r.chiffres_non_verifies)}. "
                "Vérifiez-les dans le document avant de les utiliser.",
                icon=":material/warning:",
                title="Chiffres non vérifiés",
            )
        st.caption(
            f"Banque : {r.banque or 'les trois'} · {r.modele} · "
            f"découpage {en_minuscule(LIBELLES_DECOUPAGE[r.decoupage])} · {r.duree:.1f} s"
        )

        if r.citations:
            st.subheader("Sources citées")
            for i in r.citations:
                e = r.extraits[i - 1]
                with st.expander(f"[{i}] {e.banque}, {e.fichier}, page {e.page}", icon=":material/description:"):
                    st.text(e.texte)

        with st.expander("Tous les extraits retrouvés par la recherche"):
            st.dataframe(
                pd.DataFrame(
                    [
                        {"n°": i, "banque": e.banque, "page": e.page, "similarité": e.similarite,
                         "début du texte": e.texte[:150].replace("\n", " ")}
                        for i, e in enumerate(r.extraits, start=1)
                    ]
                ),
                hide_index=True,
                alt="Extraits retrouvés, avec leur banque, leur page et leur similarité avec la question",
            )

# --- Indicateurs ---------------------------------------------------------------------------------
with onglet_indicateurs:
    st.markdown(
        "Les 5 indicateurs clés extraits automatiquement (sortie structurée Pydantic), comparés aux "
        "valeurs vérifiées à la main dans les documents."
    )
    indicateurs = charger(DOSSIER_RESULTATS / f"indicateurs_{modele.replace(':', '-')}.csv")
    if indicateurs is None:
        st.info(
            f"Pas encore de résultats pour {modele}. Lancez `python scripts/extraire_indicateurs.py "
            f"--modele {modele}`.",
            icon=":material/info:",
        )
    else:
        with st.container(horizontal=True):
            st.metric("Valeurs exactes", f"{int(indicateurs['correct'].sum())}/{len(indicateurs)}", border=True)
            st.metric("Citations vérifiées", f"{int(indicateurs['verifie'].sum())}/{len(indicateurs)}", border=True)
        tableau = indicateurs.assign(
            affichage=[format_fr(v, u) for v, u in zip(indicateurs["valeur"], indicateurs["unite"], strict=True)]
        ).pivot(index="indicateur", columns="banque", values="affichage")
        st.dataframe(tableau, alt="Indicateurs extraits par banque")
        colonnes = ["banque", "indicateur", "valeur", "unite", "valeur_attendue",
                    "correct", "verifie", "page", "citation"]
        st.dataframe(
            indicateurs[colonnes],
            hide_index=True,
            column_config={
                "correct": st.column_config.CheckboxColumn("exacte"),
                "verifie": st.column_config.CheckboxColumn("citation vérifiée"),
                "valeur_attendue": "valeur vérifiée à la main",
            },
            alt="Détail des indicateurs extraits avec la valeur attendue et la page source",
        )

# --- Évaluation ---------------------------------------------------------------------------------
with onglet_evaluation:
    st.markdown(
        "Résultats sur 30 questions vérifiées à la main : 25 questions dont la réponse est dans les "
        "documents et 5 questions hors corpus, auxquelles le système doit refuser de répondre."
    )
    synthese = charger(DOSSIER_RESULTATS / "synthese.csv")
    if synthese is None:
        st.info("Pas encore de résultats. Lancez `python scripts/evaluer.py --tout`.", icon=":material/info:")
    else:
        st.dataframe(synthese, hide_index=True, alt="Synthèse de l'évaluation par modèle et par découpage")
        st.bar_chart(
            synthese.assign(configuration=synthese["modèle"] + " · " + synthese["découpage"]),
            x="configuration",
            y="exactitude globale (%)",
            horizontal=True,
            alt="Exactitude globale par configuration",
        )
        detail = charger(DOSSIER_RESULTATS / f"evaluation_{modele.replace(':', '-')}_{decoupage}.csv")
        if detail is not None:
            st.subheader(f"Détail : {modele} · {en_minuscule(LIBELLES_DECOUPAGE[decoupage])}")
            st.dataframe(
                detail[["id", "exact", "recherche_ok", "citation_ok", "refus", "chiffres_non_verifies",
                        "pages_citees", "duree_s", "question", "reponse"]],
                hide_index=True,
                column_config={
                    "exact": st.column_config.CheckboxColumn("exacte"),
                    "recherche_ok": st.column_config.CheckboxColumn("recherche"),
                    "citation_ok": st.column_config.CheckboxColumn("citation"),
                    "refus": st.column_config.CheckboxColumn("refus"),
                },
                alt="Détail de l'évaluation question par question",
            )

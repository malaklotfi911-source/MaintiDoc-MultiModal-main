"""Etape 8 - Interface Streamlit du SAV agentique.

Lancement :  streamlit run app_sav.py
(le serveur MCP doit tourner : python rag_server.py)
"""
import asyncio
import os

import streamlit as st

from orchestrateur import ask_sav, build_sav

LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b")
VLM_MODEL = os.getenv("VLM_MODEL", "qwen2.5vl:3b")

st.set_page_config(page_title="SAV agentique", page_icon="🛠️", layout="wide")


def decrire_photo(octets):
    """Le modele de vision decrit la photo ou la capture d'ecran."""
    import ollama
    reponse = ollama.chat(
        model=VLM_MODEL,
        messages=[{
            "role": "user",
            "content": "Decris en francais, en 3 phrases, ce que montre cette image "
                       "(appareil, panne visible, message d'erreur).",
            "images": [octets],
        }],
        options={"num_ctx": 4096},
    )
    return reponse["message"]["content"]


async def poser(question):
    app = await build_sav()
    return await ask_sav(app, question)


def afficher_details(details):
    st.caption(f"Agent choisi : {details['route']}")
    if details["outils"]:
        st.caption("Outils appelés : " + " ; ".join(details["outils"]))
    nb = len(details["sources"]) + len(details["images"])
    if nb:
        with st.expander(f"Sources ({nb})"):
            for s in details["sources"]:
                st.write(f"📄 {s}")
            for im in details["images"]:
                st.image(im["path"], caption=im["ref"])


if "historique" not in st.session_state:
    st.session_state.historique = []
if "photos" not in st.session_state:
    st.session_state.photos = {}

with st.sidebar:
    st.header("Photo (optionnel)")
    photo = st.file_uploader("Photo ou capture d'écran", type=["png", "jpg", "jpeg"])
    if photo:
        st.image(photo)
    if st.button("Effacer la conversation"):
        st.session_state.historique = []
        st.rerun()
    st.caption(f"LLM : {LLM_MODEL} · VLM : {VLM_MODEL}")
    st.caption("Serveur MCP : http://127.0.0.1:8000/mcp")

st.title("Service après-vente — agents LangGraph + MCP")
st.caption("Orchestrateur → agent dépanneur (RAG multimodal via MCP) / agent vérificateur de garantie")

for msg in st.session_state.historique:
    with st.chat_message(msg["role"]):
        st.markdown(msg["contenu"])
        if msg.get("details"):
            afficher_details(msg["details"])

question = st.chat_input("Posez votre question (panne, procédure, garantie SN-1001...)")
if question:
    st.session_state.historique.append({"role": "user", "contenu": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            question_complete = question
            if photo:
                cle = f"{photo.name}-{photo.size}"
                if cle not in st.session_state.photos:
                    with st.spinner("Analyse de la photo..."):
                        st.session_state.photos[cle] = decrire_photo(photo.getvalue())
                question_complete += "\n\nDescription de la photo jointe : " + st.session_state.photos[cle]
            with st.spinner("Les agents travaillent..."):
                resultat = asyncio.run(poser(question_complete))
            st.markdown(resultat["reponse"])
            afficher_details(resultat)
            st.session_state.historique.append(
                {"role": "assistant", "contenu": resultat["reponse"], "details": resultat})
        except Exception as e:
            st.error(f"Erreur : {e}. Le serveur MCP (python rag_server.py) et Ollama sont-ils lancés ?")
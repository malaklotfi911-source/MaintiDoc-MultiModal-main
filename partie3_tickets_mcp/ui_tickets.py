"""Etape 3 - Interface Streamlit : brouillon de ticket + approbation humaine.

Utilisation dans app.py :
    from ui_tickets import render_tickets_mode
    render_tickets_mode()
"""
import os
import uuid

import streamlit as st

from service_maintenance import DEMO_KEYS, ServiceError, default_service
from workflow_tickets import ClientLocal, build_workflow, decider, demarrer, redacteur_simple


@st.cache_resource
def _service():
    return default_service()  # exige MAINTIDOC_APPROVAL_SECRET


def _reset():
    for k in ("tk_thread", "tk_infos", "tk_final", "tk_graph", "tk_user"):
        st.session_state.pop(k, None)


def render_tickets_mode():
    st.subheader("Créer un ticket avec approbation humaine")
    st.info("Le système lit l'historique de l'équipement et écrit un **brouillon**. "
            "**Rien n'est créé** tant que vous n'avez pas cliqué sur « Approuver ».")

    if not os.getenv("MAINTIDOC_APPROVAL_SECRET"):
        st.error("La variable MAINTIDOC_APPROVAL_SECRET n'est pas définie (16 caractères minimum). "
                 "Fermez l'application, définissez-la, puis relancez.")
        return
    try:
        service = _service()
    except Exception as e:
        st.error(f"Service indisponible : {e}")
        return

    user_id = st.selectbox("Utilisateur (démo)", list(DEMO_KEYS), key="tk_user_sel",
                           on_change=_reset,
                           help="Chaque utilisateur n'a accès qu'à ses équipements : "
                                "tech_amine → EQ-1001, EQ-1002 ; tech_sara → EQ-2001.")
    equipement = st.text_input("Équipement", "EQ-1001")
    demande = st.text_area("Décrivez le problème", "Fuite d'huile sur la pompe P1 depuis ce matin")

    if st.button("Préparer le brouillon"):
        _reset()
        try:
            client = ClientLocal(service, DEMO_KEYS[user_id])
            graph = build_workflow(client, service.issue_approval_token, redacteur_simple)
            thread = uuid.uuid4().hex
            st.session_state.tk_infos = demarrer(graph, thread, user_id, equipement.strip(), demande)
            st.session_state.tk_graph = graph
            st.session_state.tk_thread = thread
            st.session_state.tk_user = user_id
        except ServiceError as e:
            st.error(f"Refusé : {e}")
        except Exception as e:
            st.error(f"Erreur : {e}")

    infos = st.session_state.get("tk_infos")
    if infos and "tk_final" not in st.session_state:
        st.markdown("### Brouillon à approuver")
        st.write(f"**Équipement** : {infos['equipment_id']}")
        st.write(f"**Titre** : {infos['brouillon']['title']}")
        st.write("**Description** :")
        # text_area en lecture seule : texte brut, jamais interprete (le texte vient d'un utilisateur)
        st.text_area("Description du brouillon", infos["brouillon"]["description"], height=150,
                     disabled=True, label_visibility="collapsed")
        ouverts = infos["tickets_ouverts"]
        st.write("**Tickets déjà ouverts** : " +
                 (", ".join(f"{t['ticket_id']} ({t['title']})" for t in ouverts) or "aucun"))
        c1, c2 = st.columns(2)
        if c1.button("✅ Approuver et créer", type="primary"):
            st.session_state.tk_final = decider(st.session_state.tk_graph, st.session_state.tk_thread,
                                                st.session_state.tk_user, True)
            st.rerun()
        if c2.button("❌ Annuler"):
            st.session_state.tk_final = decider(st.session_state.tk_graph, st.session_state.tk_thread,
                                                st.session_state.tk_user, False)
            st.rerun()

    final = st.session_state.get("tk_final")
    if final:
        (st.success if "resultat" in final else st.warning)(final["message"])

    if equipement.strip():
        try:
            tickets = service.get_open_tickets(user_id, equipement.strip())
            with st.expander(f"Tickets ouverts sur {equipement.strip()} ({len(tickets)})"):
                st.json(tickets)
        except ServiceError:
            pass

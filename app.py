import asyncio
import pathlib
import sys
import tempfile
import streamlit as st
import config as C
import tools
from agent import build_agent, ask_agent, ask_rag
from ingest import ingest_pdf, describe_photo, list_documents

# --- Partie 2 : SAV agentique (LangGraph + MCP), dans le dossier partie2_sav_agentique ---
sys.path.insert(0, str(pathlib.Path(__file__).parent / "partie2_sav_agentique"))
MODE_SAV = "SAV agentique (orchestrateur)"

st.set_page_config(page_title="MaintiDoc", page_icon="🔧")


@st.cache_resource
def get_agent():
    return build_agent()


async def ask_sav_async(question):
    from orchestrateur import ask_sav, build_sav
    app = await build_sav()
    return await ask_sav(app, question)


def unique_sources():
    seen, out = set(), []
    for s in tools.SOURCES:
        key = (s.get("source"), s.get("page"), s.get("type"), s.get("image_path"))
        if key not in seen:
            seen.add(key); out.append(dict(s))
    return out


def show_extras(m):
    if m.get("route"):  # mode SAV agentique
        st.caption(f"Agent choisi : {m['route']}")
        if m.get("tools"):
            st.caption("Outils appelés : " + " ; ".join(m["tools"]))
        nb = len(m.get("sav_sources", [])) + len(m.get("sav_images", []))
        if nb:
            with st.expander(f"Sources ({nb})"):
                for src in m.get("sav_sources", []):
                    st.write(f"📄 {src}")
                for im in m.get("sav_images", []):
                    st.image(im["path"], caption=im["ref"])
        return
    if m.get("tools"):
        st.caption("Outils appelés : " + " ; ".join(m["tools"]))
    if m.get("sources"):
        with st.expander(f"Sources ({len(m['sources'])})"):
            for s in m["sources"]:
                st.caption(f"{s.get('source')} — p.{s.get('page')} ({s.get('type')})")
                if s.get("image_path"):
                    st.image(s["image_path"])


# ---------------- Barre latérale ----------------
with st.sidebar:
    st.header("1. Document")
    pdf = st.file_uploader("Charger un PDF", type="pdf")
    if pdf and st.button("Indexer le document"):
        p = pathlib.Path(tempfile.gettempdir()) / pdf.name
        p.write_bytes(pdf.getvalue())
        with st.status("Indexation…") as s:
            stats = ingest_pdf(str(p), progress=lambda m: s.update(label=m))
        st.success(f"{stats['pages']} pages, {stats['tables']} tableaux, {stats['images']} images")

    try:
        docs = list_documents()
    except Exception:
        docs = {}
        st.warning("Base PGVector injoignable (docker compose up -d). Seul le mode SAV fonctionne.")
    if docs:
        doc = st.selectbox("Document interrogé", list(docs),
                           format_func=lambda n: f"{n} ({docs[n]} p.)")
    else:
        doc = None
        st.info("Aucun document indexé. Chargez un PDF puis cliquez sur « Indexer le document ».")
    tools.ACTIVE_DOC["name"] = doc

    st.header("2. Mode")
    mode = st.radio("Pipeline", ["Agent LangChain", "RAG simple", MODE_SAV],
                    help="Agent : le modèle choisit lui-même ses outils de recherche. "
                         "RAG simple : une seule recherche, puis la réponse. "
                         "SAV agentique : un orchestrateur LangGraph choisit entre l'agent dépanneur "
                         "(RAG via serveur MCP) et l'agent vérificateur de garantie.")
    with st.expander("Photo (optionnel)"):
        photo = st.file_uploader("Photo d'équipement", type=["png", "jpg", "jpeg"])
    if st.button("Effacer la conversation"):
        st.session_state.chat = []
        st.rerun()
    st.caption(f"LLM : {C.LLM_MODEL} · VLM : {C.VLM_MODEL}")

# ---------------- Zone principale ----------------
st.title("MaintiDoc — RAG multimodal agentique")
st.caption("Texte, tableaux et figures de vos PDF — LLM local (Ollama), index PGVector.")

if "chat" not in st.session_state:
    st.session_state.chat = []

for m in st.session_state.chat:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        show_extras(m)

if q := st.chat_input("Posez votre question sur le document…", disabled=(doc is None and mode != MODE_SAV)):
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.chat]
    st.session_state.chat.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    full_q = q
    if photo:
        p = pathlib.Path(tempfile.gettempdir()) / photo.name
        p.write_bytes(photo.getvalue())
        full_q += f"\n\n[Description automatique de la photo jointe : {describe_photo(str(p))}]"
    tools.SOURCES.clear()
    with st.chat_message("assistant"):
        with st.spinner("Recherche…"):
            if mode == MODE_SAV:
                try:
                    res = asyncio.run(ask_sav_async(full_q))
                    ans, calls = res["reponse"], res["outils"]
                    msg = {"role": "assistant", "content": ans, "tools": calls,
                           "route": res["route"], "sav_sources": res["sources"],
                           "sav_images": res["images"]}
                except Exception as e:
                    ans = (f"Erreur : {e}. Le serveur MCP (python rag_server.py dans "
                           "partie2_sav_agentique) et Ollama sont-ils lancés ?")
                    msg = {"role": "assistant", "content": ans}
            else:
                if mode == "Agent LangChain":
                    ans, calls = ask_agent(get_agent(), history, full_q)
                else:
                    ans, calls = ask_rag(history, full_q)
                msg = {"role": "assistant", "content": ans, "tools": calls,
                       "sources": unique_sources()}
        st.markdown(ans)
        show_extras(msg)
    st.session_state.chat.append(msg)
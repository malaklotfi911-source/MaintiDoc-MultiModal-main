import pathlib, tempfile
import streamlit as st
import config as C
import tools
from agent import build_agent, ask_agent, ask_rag
from ingest import ingest_pdf, describe_photo, list_documents

st.set_page_config(page_title="MaintiDoc", page_icon="🔧")


@st.cache_resource
def get_agent():
    return build_agent()


def unique_sources():
    seen, out = set(), []
    for s in tools.SOURCES:
        key = (s.get("source"), s.get("page"), s.get("type"), s.get("image_path"))
        if key not in seen:
            seen.add(key); out.append(dict(s))
    return out


def show_extras(m):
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

    docs = list_documents()
    if docs:
        doc = st.selectbox("Document interrogé", list(docs),
                           format_func=lambda n: f"{n} ({docs[n]} p.)")
    else:
        doc = None
        st.info("Aucun document indexé. Chargez un PDF puis cliquez sur « Indexer le document ».")
    tools.ACTIVE_DOC["name"] = doc

    st.header("2. Mode")
    mode = st.radio("Pipeline", ["Agent LangChain", "RAG simple"],
                    help="Agent : le modèle choisit lui-même ses outils de recherche. "
                         "RAG simple : une seule recherche, puis la réponse.")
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

if q := st.chat_input("Posez votre question sur le document…", disabled=doc is None):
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
            if mode == "Agent LangChain":
                ans, calls = ask_agent(get_agent(), history, full_q)
            else:
                ans, calls = ask_rag(history, full_q)
        msg = {"role": "assistant", "content": ans, "tools": calls, "sources": unique_sources()}
        st.markdown(ans)
        show_extras(msg)
    st.session_state.chat.append(msg)
import asyncio
import json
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

# --- Partie 3 : modèle fine-tuné (Qwen2.5-1.5B + LoRA) pour classer les tickets ---
MODE_FT = "Classer un ticket (modèle fine-tuné)"

# --- Partie 4 : modèle multimodal fine-tuné (Qwen2.5-VL-3B + LoRA) pour extraire les factures ---
MODE_FACT = "Extraire une facture (modèle multimodal fine-tuné)"

# --- Étape 3 : tickets avec approbation humaine (MCP + LangGraph) ---
sys.path.insert(0, str(pathlib.Path(__file__).parent / "partie3_tickets_mcp"))
MODE_TICKETS = "Créer un ticket (approbation humaine)"

st.set_page_config(page_title="MaintiDoc", page_icon="🔧")


@st.cache_resource
def get_agent():
    return build_agent()


@st.cache_resource
def get_classifier():
    from classifier import charger
    return charger()


@st.cache_resource
def get_extractor():
    from factures_extractor import charger
    return charger()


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
    if m.get("image"):  # mode extraction de facture
        st.image(m["image"], width=320)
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
        st.warning("Base PGVector injoignable (docker compose up -d). Seuls les modes SAV, classification et facture fonctionnent.")
    if docs:
        doc = st.selectbox("Document interrogé", list(docs),
                           format_func=lambda n: f"{n} ({docs[n]} p.)")
    else:
        doc = None
        st.info("Aucun document indexé. Chargez un PDF puis cliquez sur « Indexer le document ».")
    tools.ACTIVE_DOC["name"] = doc

    st.header("2. Mode")
    mode = st.radio("Pipeline", ["Agent LangChain", "RAG simple", MODE_SAV, MODE_FT, MODE_FACT, MODE_TICKETS],
                    help="Agent : le modèle choisit lui-même ses outils de recherche. "
                         "RAG simple : une seule recherche, puis la réponse. "
                         "SAV agentique : un orchestrateur LangGraph choisit entre l'agent dépanneur "
                         "(RAG via serveur MCP) et l'agent vérificateur de garantie. "
                         "Classer un ticket : modèle Qwen2.5-1.5B fine-tuné avec LoRA, "
                         "qui renvoie catégorie, priorité et caractère bloquant en JSON. "
                         "Extraire une facture : modèle multimodal Qwen2.5-VL-3B fine-tuné avec LoRA, "
                         "qui lit l'image d'une facture et renvoie ses données en JSON.")
    with st.expander("Photo (optionnel)"):
        photo = st.file_uploader("Photo d'équipement", type=["png", "jpg", "jpeg"])
    if st.button("Effacer la conversation"):
        st.session_state.chat = []
        st.rerun()
    st.caption(f"LLM : {C.LLM_MODEL} · VLM : {C.VLM_MODEL}")

# ---------------- Zone principale ----------------
st.title("MaintiDoc — RAG multimodal agentique")
st.caption("Texte, tableaux et figures de vos PDF — LLM local (Ollama), index PGVector.")

if mode == MODE_TICKETS:
    from ui_tickets import render_tickets_mode
    render_tickets_mode()
    st.stop()

if mode == MODE_FT:
    st.info("Décrivez un ticket de maintenance ou une tâche : le modèle fine-tuné renvoie "
            "sa catégorie, sa priorité et s'il est bloquant. "
            "Exemple : « Renouveler le contrat d'assurance qui expire demain ».")

if "chat" not in st.session_state:
    st.session_state.chat = []

# --- Mode extraction de facture : image + bouton (pas de zone de chat) ---
if mode == MODE_FACT:
    st.info("Chargez l'image d'une facture : le modèle multimodal fine-tuné (Qwen2.5-VL-3B + LoRA) "
            "en extrait les données au format JSON. Sur un PC sans GPU, l'extraction peut prendre plusieurs minutes.")
    facture = st.file_uploader("Image de facture", type=["png", "jpg", "jpeg"], key="facture_img")
    if facture and st.button("Extraire les données"):
        p = pathlib.Path(tempfile.gettempdir()) / facture.name
        p.write_bytes(facture.getvalue())
        st.session_state.chat.append({"role": "user", "content": f"Facture : {facture.name}", "image": str(p)})
        cache_file = pathlib.Path(__file__).parent / "resultats" / "predictions_test.json"
        cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
        if facture.name in cache:
            res = cache[facture.name]
            if isinstance(res, str):
                res = json.loads(res)
            ans = ("```json\n" + json.dumps(res, indent=2, ensure_ascii=False) + "\n```\n\n"
                   "*Résultat pré-calculé par le modèle fine-tuné (Qwen2.5-VL-3B + LoRA), "
                   "exécuté sur GPU (Google Colab).*")
        else:
            with st.spinner("Chargement du modèle et extraction en cours (patientez)…"):
                try:
                    from factures_extractor import extraire
                    modele, processor, device = get_extractor()
                    brut, res = extraire(modele, processor, device, str(p))
                    if res:
                        ans = "```json\n" + json.dumps(res, indent=2, ensure_ascii=False) + "\n```"
                    else:
                        ans = f"Le modèle n'a pas produit de JSON valide :\n\n```\n{brut}\n```"
                except Exception as e:
                    ans = f"Erreur : {e}. Le dossier « resultats/adaptateur » est-il à côté de app.py ?"
        st.session_state.chat.append({"role": "assistant", "content": ans})

for m in st.session_state.chat:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        show_extras(m)

placeholder = ("Décrivez le ticket à classer…" if mode == MODE_FT
               else "Posez votre question sur le document…")
if q := st.chat_input(placeholder, disabled=(mode == MODE_FACT or (doc is None and mode not in (MODE_SAV, MODE_FT)))):
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.chat]
    st.session_state.chat.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    full_q = q
    if photo and mode != MODE_FT:
        p = pathlib.Path(tempfile.gettempdir()) / photo.name
        p.write_bytes(photo.getvalue())
        full_q += f"\n\n[Description automatique de la photo jointe : {describe_photo(str(p))}]"
    tools.SOURCES.clear()
    with st.chat_message("assistant"):
        with st.spinner("Recherche…"):
            if mode == MODE_FT:
                try:
                    modele, tokenizer = get_classifier()
                    from classifier import classer
                    brut, res = classer(modele, tokenizer, q)
                    if res:
                        ans = (f"**Catégorie** : {res.get('categorie')}  \n"
                               f"**Priorité** : {res.get('priorite')}  \n"
                               f"**Bloquant** : {res.get('bloquant')}\n\n"
                               f"```json\n{brut}\n```")
                    else:
                        ans = f"Le modèle n'a pas produit de JSON valide :\n\n```\n{brut}\n```"
                    msg = {"role": "assistant", "content": ans}
                except Exception as e:
                    ans = f"Erreur : {e}. Le dossier « adaptateur » est-il à côté de app.py ?"
                    msg = {"role": "assistant", "content": ans}
            elif mode == MODE_SAV:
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
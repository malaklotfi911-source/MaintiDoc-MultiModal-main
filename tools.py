"""Outils de recherche exposés à l'agent LangChain."""
from langchain_core.tools import tool
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters
from llama_index.core.vector_stores.types import VectorStoreQuery
from stores import text_index, clip, clip_store

SOURCES: list[dict] = []        # références collectées pendant une question (affichées dans l'UI)
ACTIVE_DOC = {"name": None}     # document interrogé (None = tous les documents)


def _filters(typ: str | None = None):
    fs = []
    if typ:
        fs.append(MetadataFilter(key="type", value=typ))
    if ACTIVE_DOC["name"]:
        fs.append(MetadataFilter(key="source", value=ACTIVE_DOC["name"]))
    return MetadataFilters(filters=fs) if fs else None


def _fmt(nodes) -> str:
    lines = []
    for n in nodes:
        m = n.metadata
        SOURCES.append(m)
        lines.append(f"[{m.get('source')} p.{m.get('page')} | {m.get('type')}]\n{n.get_content().replace('<br>', ' ; ')[:1200]}")
    return "\n\n---\n\n".join(lines) or "Aucun résultat."


def _search(q: str, k: int, typ: str | None):
    kw = {}
    f = _filters(typ)
    if f:
        kw["filters"] = f
    return [r.node for r in text_index().as_retriever(similarity_top_k=k, **kw).retrieve(q)]


def _clip_search(q: str, k: int = 3):
    vec = clip().encode(q).tolist()
    res = clip_store().query(VectorStoreQuery(query_embedding=vec, similarity_top_k=k, filters=_filters()))
    return res.nodes


@tool
def rechercher_texte(requete: str) -> str:
    """Recherche dans le texte du document. À utiliser pour les explications, procédures, définitions."""
    return _fmt(_search(requete, 5, "text"))


@tool
def rechercher_tableaux(requete: str) -> str:
    """Recherche dans les tableaux (valeurs, spécifications, résultats chiffrés, comparatifs)."""
    return _fmt(_search(requete, 3, "table"))


@tool
def rechercher_figures(requete: str) -> str:
    """Recherche de figures/schémas : par leur description textuelle et par similarité visuelle (CLIP)."""
    return _fmt(_search(requete, 3, "image") + _clip_search(requete, 3))


@tool
def rechercher_images_clip(requete: str) -> str:
    """Recherche visuelle CLIP : trouve les images dont le contenu correspond à la requête (de préférence en anglais)."""
    return _fmt(_clip_search(requete))


def recuperer_contexte(question: str) -> str:
    """Utilisé par le mode « RAG simple » : récupère texte, tableaux et figures d'un seul coup."""
    return _fmt(_search(question, 4, "text") + _search(question, 2, "table") + _search(question, 2, "image"))


TOOLS = [rechercher_texte, rechercher_tableaux, rechercher_figures, rechercher_images_clip]
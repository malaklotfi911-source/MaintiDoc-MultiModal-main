"""Etape 4 - Serveur MCP qui expose l'outil RAG multimodal.

Lancement :  python rag_server.py
Le serveur ecoute sur  http://127.0.0.1:8000/mcp  (Streamable HTTP).
"""
import pathlib

import chromadb
from mcp.server.fastmcp import FastMCP

BASE = pathlib.Path(__file__).parent
CHROMA_DIR = str(BASE / "chroma_db")
TEXT_MODEL = "BAAI/bge-m3"
CLIP_MODEL = "clip-ViT-B-32"

mcp = FastMCP("sav-rag-multimodal", host="127.0.0.1", port=8000)

_cache = {}


def _model(name):
    """Charge un modele une seule fois."""
    if name not in _cache:
        from sentence_transformers import SentenceTransformer
        _cache[name] = SentenceTransformer(name)
    return _cache[name]


def _collection(name):
    return chromadb.PersistentClient(path=CHROMA_DIR).get_collection(name)


@mcp.tool()
def rag_multimodal(question: str) -> str:
    """Recherche dans le document PDF (manuel) : renvoie les passages de texte
    les plus pertinents ET les images/figures les plus proches de la question,
    avec le nom du fichier et la page."""
    lignes = []

    # 1) recherche dans le texte
    vec = _model(TEXT_MODEL).encode(question, normalize_embeddings=True)
    res = _collection("texte").query(query_embeddings=[vec.tolist()], n_results=4)
    lignes.append("=== PASSAGES DE TEXTE ===")
    for doc, meta in zip(res["documents"][0], res["metadatas"][0]):
        lignes.append(f"[{meta['source']} p.{meta['page']}] {doc}")

    # 2) recherche d'images avec CLIP (texte -> image)
    vec = _model(CLIP_MODEL).encode(question, normalize_embeddings=True)
    res = _collection("images").query(query_embeddings=[vec.tolist()], n_results=2)
    lignes.append("=== IMAGES TROUVEES ===")
    for meta in res["metadatas"][0]:
        chemin = str(BASE / meta["path"])
        lignes.append(f"IMAGE: {chemin} | {meta['source']} p.{meta['page']}")

    return "\n".join(lignes)

if __name__ == "__main__":
    print("Chargement des modeles (1 a 2 minutes)...")
    _model(TEXT_MODEL)
    _model(CLIP_MODEL)
    print("Modeles charges. Serveur MCP sur http://127.0.0.1:8000/mcp (Ctrl+C pour arreter)")
    mcp.run(transport="streamable-http")
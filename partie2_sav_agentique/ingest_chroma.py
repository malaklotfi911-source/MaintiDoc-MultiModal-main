"""Etape 3 - Indexation d'un PDF dans ChromaDB (texte + images).

Utilisation :  python ingest_chroma.py "attention is all you need.pdf"
"""
import io
import pathlib
import sys

try:
    import pymupdf as fitz  # PyMuPDF (nouveau nom)
except ImportError:
    import fitz

import chromadb
from PIL import Image

CHROMA_DIR = "chroma_db"
IMG_DIR = pathlib.Path("images")
TEXT_MODEL = "BAAI/bge-m3"        # embeddings du texte
CLIP_MODEL = "clip-ViT-B-32"      # embeddings des images (CLIP)


def chunk_text(text, size=900, overlap=150):
    """Decoupe un texte en morceaux qui se chevauchent."""
    text = " ".join(text.split())
    chunks, i = [], 0
    while i < len(text):
        chunks.append(text[i:i + size])
        i += size - overlap
    return chunks


def extract(pdf_path):
    """Lit le PDF et renvoie (liste de textes, liste d'images)."""
    pdf = pathlib.Path(pdf_path)
    IMG_DIR.mkdir(exist_ok=True)
    doc = fitz.open(pdf)
    texts, images = [], []
    for num, page in enumerate(doc, start=1):
        # 1) texte
        for k, chunk in enumerate(chunk_text(page.get_text())):
            if len(chunk) > 50:
                texts.append({"id": f"{pdf.stem}-p{num}-t{k}", "text": chunk,
                              "meta": {"source": pdf.name, "page": num}})
        # 2) images integrees dans le PDF
        for k, info in enumerate(page.get_images(full=True)):
            pix = fitz.Pixmap(doc, info[0])
            if pix.width < 80 or pix.height < 80:
                continue
            if pix.n - pix.alpha >= 4:          # CMYK -> RGB
                pix = fitz.Pixmap(fitz.csRGB, pix)
            path = IMG_DIR / f"{pdf.stem}_p{num}_i{k}.png"
            pix.save(str(path))
            images.append({"id": f"{pdf.stem}-p{num}-i{k}", "path": str(path),
                           "meta": {"source": pdf.name, "page": num, "path": str(path)}})
        # 3) figures dessinees en vectoriel
        for k, rect in enumerate(page.cluster_drawings()):
            if rect.width < 100 or rect.height < 80:
                continue
            pix = page.get_pixmap(clip=rect, dpi=150)
            path = IMG_DIR / f"{pdf.stem}_p{num}_v{k}.png"
            pix.save(str(path))
            images.append({"id": f"{pdf.stem}-p{num}-v{k}", "path": str(path),
                           "meta": {"source": pdf.name, "page": num, "path": str(path)}})
    return texts, images


def ingest(pdf_path):
    from sentence_transformers import SentenceTransformer

    texts, images = extract(pdf_path)
    print(f"{len(texts)} morceaux de texte, {len(images)} images trouves")

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    for name in ("texte", "images"):
        try:
            client.delete_collection(name)
        except Exception:
            pass
    col_txt = client.create_collection("texte", metadata={"hnsw:space": "cosine"})
    col_img = client.create_collection("images", metadata={"hnsw:space": "cosine"})

    print("Embeddings du texte...")
    txt_model = SentenceTransformer(TEXT_MODEL)
    vecs = txt_model.encode([t["text"] for t in texts], normalize_embeddings=True,
                            show_progress_bar=True)
    col_txt.add(ids=[t["id"] for t in texts], documents=[t["text"] for t in texts],
                embeddings=vecs.tolist(), metadatas=[t["meta"] for t in texts])

    if images:
        print("Embeddings des images (CLIP)...")
        clip = SentenceTransformer(CLIP_MODEL)
        pics = [Image.open(i["path"]).convert("RGB") for i in images]
        vecs = clip.encode(pics, normalize_embeddings=True)
        col_img.add(ids=[i["id"] for i in images],
                    documents=[f"Figure page {i['meta']['page']}" for i in images],
                    embeddings=vecs.tolist(), metadatas=[i["meta"] for i in images])
    print(f"Termine : {col_txt.count()} textes et {col_img.count()} images dans ChromaDB.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('Usage : python ingest_chroma.py "fichier.pdf"')
    ingest(sys.argv[1])
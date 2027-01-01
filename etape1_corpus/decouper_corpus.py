"""Etape 1 - Decoupe les PDF du corpus en "chunks" avec metadonnees.

  python etape1_corpus\\decouper_corpus.py
Entree  : corpus/inventaire.csv et corpus/<famille>/*.pdf
Sortie  : corpus/chunks.jsonl   (1 ligne JSON par morceau)   et   corpus/rapport_decoupage.txt

Metadonnees de chaque chunk : chunk_id, doc, famille, page, langue, version, acces, type, text.
  - type   : "texte" ou "tableau" (tableaux detectes par PyMuPDF, gardes en Markdown)
  - acces  : "public" (tous les manuels du corpus sont publics). Le champ existe pour que le
             controle des droits d'acces (Etape 1 de la feuille de route) puisse filtrer.
  - Pages sans texte (scan) : comptees dans le rapport, OCR seulement avec --ocr (Tesseract requis).
"""
import csv
import json
import pathlib
import re
import sys

RACINE = pathlib.Path(__file__).resolve().parent.parent / "corpus"
MAX_CAR, CHEVAUCHEMENT, MIN_CAR = 900, 150, 60

MOTS_FR = {"le", "la", "les", "des", "du", "de", "et", "est", "pour", "avec", "une", "un", "sur", "dans",
           "pas", "que", "vous", "compresseur", "pompe", "huile", "entretien", "d'air"}
MOTS_EN = {"the", "and", "of", "to", "is", "for", "with", "that", "this", "be", "not", "pump", "oil",
           "maintenance", "must", "are", "or"}
MOTIFS_VERSION = [
    r"(?i:\brev(?:ision)?\b)\.?\s*[:\-]?\s*([A-Z]\b|\d{1,2}(?:\.\d{1,2})?\b)",  # Rev. E, Revision 02
    r"\b(\d{2}[./]\d{4})\b",                      # 03.2025
    r"\b((?:19|20)\d{2}[-/]\d{2}[-/]\d{2})\b",   # 2026-02-04
    r"(?i:\b(?:edition|édition)\b)\s+(\d{2}/\d{4})",
]


def detecter_langue(texte):
    mots = re.findall(r"[a-zàâçéèêëîïôûùüÿ']+", texte.lower())
    fr, en = sum(m in MOTS_FR for m in mots), sum(m in MOTS_EN for m in mots)
    if fr + en < 5:
        return "inconnue"
    return "fr" if fr > en else "en"


def detecter_version(texte_debut):
    for motif in MOTIFS_VERSION:
        m = re.search(motif, texte_debut)
        if m:
            return m.group(1)
    return "inconnue"


def nettoyer(texte):
    texte = texte.replace("\u00ad", "").replace("\x00", "")
    texte = re.sub(r"-\n(?=[a-zà-ÿ])", "", texte)          # mots coupes en fin de ligne
    texte = re.sub(r"[ \t]+", " ", texte)
    texte = re.sub(r"\n{3,}", "\n\n", texte)
    return texte.strip()


def decouper(texte, max_car=MAX_CAR, chevauchement=CHEVAUCHEMENT):
    """Coupe a la limite d'un paragraphe ou d'une phrase, avec un petit chevauchement."""
    texte = texte.strip()
    if len(texte) <= max_car:
        return [texte] if texte else []
    morceaux, debut = [], 0
    while debut < len(texte):
        fin = min(debut + max_car, len(texte))
        if fin < len(texte):
            coupe = max(texte.rfind("\n\n", debut, fin), texte.rfind(". ", debut, fin) + 1)
            if coupe > debut + max_car // 2:
                fin = coupe
        morceau = texte[debut:fin].strip()
        if morceau:
            morceaux.append(morceau)
        if fin >= len(texte):
            break
        debut = max(fin - chevauchement, debut + 1)
    return morceaux


def tableaux_markdown(page):
    """Tableaux de la page en Markdown (liste vide si PyMuPDF n'en trouve pas)."""
    sorties = []
    try:
        for t in page.find_tables().tables:
            lignes = [[(c or "").replace("\n", " ").strip() for c in ligne] for ligne in t.extract()]
            lignes = [l for l in lignes if any(l)]
            if len(lignes) < 2 or len(lignes[0]) < 2:
                continue
            md = ["| " + " | ".join(lignes[0]) + " |", "|" + "---|" * len(lignes[0])]
            md += ["| " + " | ".join(l) + " |" for l in lignes[1:]]
            sorties.append("\n".join(md))
    except Exception:
        pass
    return sorties


def traiter_pdf(chemin, famille, ocr=False):
    import fitz
    chunks, pages_vides = [], 0
    nom = pathlib.Path(chemin).stem
    with fitz.open(chemin) as doc:
        debut = " ".join(doc[i].get_text() for i in range(min(2, doc.page_count)))
        version, langue_doc = detecter_version(debut[:3000]), detecter_langue(debut)
        for num, page in enumerate(doc, 1):
            texte = nettoyer(page.get_text())
            if len(texte) < MIN_CAR and ocr:
                try:
                    texte = nettoyer(page.get_textpage_ocr(full=True).extractText())
                except Exception:
                    texte = ""
            if len(texte) < MIN_CAR:
                pages_vides += 1
            morceaux = [("texte", m) for m in decouper(texte) if len(m) >= MIN_CAR]
            morceaux += [("tableau", t) for t in tableaux_markdown(page)]
            for i, (type_, m) in enumerate(morceaux):
                chunks.append({"chunk_id": f"{nom}_p{num:03d}_{i:02d}", "doc": nom, "famille": famille,
                               "page": num, "langue": detecter_langue(m) if len(m) > 200 else langue_doc,
                               "version": version, "acces": "public", "type": type_, "text": m})
    return chunks, pages_vides


def main():
    ocr = "--ocr" in sys.argv
    inv = list(csv.DictReader(open(RACINE / "inventaire.csv", encoding="utf-8")))
    total, rapport, vides_tot = [], [], 0
    for ligne in inv:
        chemin = RACINE / ligne["fichier"]
        if not chemin.exists():
            rapport.append(f"MANQUANT {ligne['fichier']}")
            continue
        chunks, vides = traiter_pdf(chemin, ligne["famille"], ocr)
        total += chunks
        vides_tot += vides
        rapport.append(f"{ligne['fichier']:34} {len(chunks):5} chunks  {vides:3} pages sans texte  "
                       f"version={chunks[0]['version'] if chunks else '-'}")
        print(rapport[-1])
    with open(RACINE / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in total:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    par = lambda cle: {k: sum(1 for c in total if c[cle] == k) for k in sorted({c[cle] for c in total})}
    resume = [f"\nTotal : {len(total)} chunks, {vides_tot} pages sans texte (OCR {'active' if ocr else 'non active'})",
              f"Par famille : {par('famille')}", f"Par langue  : {par('langue')}", f"Par type    : {par('type')}"]
    print("\n".join(resume))
    (RACINE / "rapport_decoupage.txt").write_text("\n".join(rapport + resume), encoding="utf-8")


if __name__ == "__main__":
    main()

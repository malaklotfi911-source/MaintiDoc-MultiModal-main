"""Etape 1 - Telecharge un corpus de manuels PDF publics (2 familles d'equipements) et le VERIFIE.

  famille "pompes"       : pompes centrifuges
  famille "compresseurs" : compresseurs d'air

Lancer depuis le dossier du projet :   python etape1_corpus\\telecharger_corpus.py
Resultat :  corpus/pompes/*.pdf   corpus/compresseurs/*.pdf   corpus/inventaire.csv

Regles : un lien mort ou un fichier qui n'est pas un vrai PDF est IGNORE et note dans le rapport.
Les PDF appartiennent a leurs fabricants : ils ne sont PAS mis sur GitHub (seul l'inventaire l'est).
"""
import csv
import hashlib
import pathlib
import sys
import urllib.parse
import urllib.request

RACINE = pathlib.Path(__file__).resolve().parent.parent / "corpus"
PAGES_MIN = 6  # en dessous, ce n'est pas un vrai manuel
TAILLE_MAX = 80 * 1024 * 1024

SOURCES = {
    "pompes": [
        "https://cms.media.wilo.com/cdndoc/wilo509835/10961893/wilo509835.pdf",
        "https://cms.media.wilo.com/dcidocpfinder/wilo753029/10680269/wilo753029.pdf",
        "https://www.pentair.com/content/dam/extranet/web/nam/berkeley/manuals/f00637-frame-mounted-centrfugal-pump-iom.pdf",
        "https://www.pentair.com/content/dam/extranet/web/nam/berkeley/manuals/be839-belt-driven-frame-mounted-centrifugal-pump-iom.pdf",
        "https://www.pentair.com/content/dam/extranet/web/nam/berkeley/manuals/f00634-type-c-close-coupled-centrifugal-iom.pdf",
        "https://prod.xylem.com/siteassets/brand/goulds-water-technology/resources/manual/model-mcs-iom-en-es-fr-im052-rev-7.pdf",
        "https://www.axflow.com/globalassets/catalog/mw/gruppo-aturia/iom-manuals/nd-series-operating-instruction-manual.pdf",
        "https://www.puffer.com/getattachment/a32d19c4-7510-42d7-bd18-77672d0deba1/A-03-309.pdf",
        "https://s3.amazonaws.com/zcom-media/sites/a0i0L00000VJ0SJQA1/media/mediamanager/GP32VVB016018-manual.pdf",
        "https://www.sulzer.com/-/media/files/products/pumps/single-stage-pumps/product-information/manuals/sks_end-suction_centrifugal_pump.pdf?la=en",
        "https://www.sulzer.com/-/media/files/products/pumps/single-stage-pumps/product-information/manuals/ses_end-suction_centrifugal_pump.pdf?la=en",
        "https://try.pumpa.eu/-/media/Files/commerce/MAS00/06/31/01_EN_Etanorm-1.pdf",
        "https://api.grundfos.com/literature/Grundfosliterature-6859757.pdf",
        "https://api.grundfos.com/literature/Grundfosliterature-3279012.pdf",
        "https://api.grundfos.com/literature/Grundfosliterature-3929721.pdf",
        "https://api.grundfos.com/literature/Grundfosliterature-6012970.pdf",
        "https://api.grundfos.com/literature/Grundfosliterature-6679374.pdf",
        "https://api.grundfos.com/literature/Grundfosliterature-2127832.pdf",
        "https://api.grundfos.com/literature/Grundfosliterature-6129037.pdf",
        "https://api.grundfos.com/literature/Grundfosliterature-6014756.pdf",
        "https://api.grundfos.com/literature/Grundfosliterature-6119840.pdf",
        "https://api.grundfos.com/literature/Grundfosliterature-5769058.pdf",
    ],
    "compresseurs": [
        "https://static.globalindustrial.com/products/pdf/84893-emax/133688_a.pdf",
        "https://cdn.shopify.com/s/files/1/0014/6237/0374/files/Chicago_Pneumatic_QRS_10hp_15hp_20hp_Instruction_Manual.pdf",
        "https://cdn.shopify.com/s/files/1/0849/3629/4686/files/EMAX-Rotary-Screw-Manual.pdf",
        "https://cdn.shopify.com/s/files/1/0014/6237/0374/files/NX_18-185_Manual.pdf",
        "https://cdn.shopify.com/s/files/1/0014/6237/0374/files/D5A_Manual.pdf",
        "https://global-uploads.webflow.com/5e94d8ed625f9c1df681e6ec/616e60d6ead489bc15f84753___q__r__qrs_3-7.5_instruction_manual_2200780021.pdf",
        "https://images.homedepot-static.com/catalog/pdfImages/09/0930bbe1-4a6e-4ade-8e71-85193ef8c857.pdf",
        "https://www.genemco.com/cdn/shop/files/ep25esp.pdf",
        "https://www.terrauniversal.com/media/asset-library/G/2/G2-7-VSD-Instruction-Book.pdf",
        "https://confluence.admin.virginia.edu/download/attachments/139788728/Kaeser%209_5869_33%20USE%20SM%20Operating%20Manual.pdf?api=v2",
        "https://confluence.its.virginia.edu/download/attachments/135989599/901843_40%20USE%20SM%2010%20Operator%20Manual%20chng%20to%20WD%204215%20%281%29%20%281%29.pdf?api=v2",
        "https://confluence.admin.virginia.edu/download/attachments/135989599/kaeser_compressor_sigma_control_manual_q.pdf?api=v2",
        "https://confluence.admin.virginia.edu/download/attachments/135989599/Kaser_manual_aircenter_sx_3.pdf?api=v2",
        "https://ia803406.us.archive.org/15/items/manualzilla-id-6038163/6038163.pdf",
        # --- ajouts (anglais et francais) ---
        "https://www.sullair.com/sites/default/files/support/products/manuals/02250247-534(r00).pdf",
        "https://sullair.com/sites/default/files/support/products/manuals/02250250-334(r02).pdf",
        "https://www.sullair.com/sites/default/files/support/products/manuals/02250241-714(r09).pdf",
        "https://azure-na-assets.contentstack.com/v3/assets/blta3c1d56420975795/blt4380bc895584a3cf/67b74edba948eb552ce4031a/IRP-Es-Manual-reciprocating-air-compressors-two-stage-models-2340-ts8-2475-2545-7100-15t-3000.pdf",
        "https://pages.uoregon.edu/jgarman/manuals/R15B.pdf",
        "https://cdn.shopify.com/s/files/1/0758/0037/9685/files/ML-Manual.pdf",
        "https://cdn.shopify.com/s/files/1/0014/6237/0374/files/OPS_Manual.pdf?1234",
        "https://images.thdstatic.com/catalog/pdfImages/2b/2ba660fc-11e8-4e3a-ad05-2dac70bad799.pdf",
        "https://images.homedepot-static.com/catalog/pdfImages/cb/cb448492-c981-4903-b28c-03742c5fa422.pdf",
        "https://www.oppaircompressor.com/uploads/Manuel-dutilisation-OPPAIR.pdf",
        "https://dealers.doosanportablepower.com/emea/documents/Service/01_Portable%20Compressors/Compressor%20Manuals/04a_7-72/46635519-A-FR-09-13-OM-772.pdf",
        "https://www.wimverhuur.be/storage/navision/product_manuals/Handleiding compressor 4,5m³ - 8m³ Atlas Copco XA(H)S 38-88 FR.pdf",
        "https://www.contimac.be/pdf/Handleiding_NL/25154_man_FR.pdf",
    ],
}


def telecharger(url):
    url = urllib.parse.quote(url, safe=":/?&=%()[]+,;@!$'*-._~#")  # espaces et accents
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (corpus-etudiant)"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read(TAILLE_MAX + 1)
    if len(data) > TAILLE_MAX:
        raise ValueError("fichier trop gros")
    return data


def analyser(chemin):
    """Renvoie (nb_pages, debut_du_texte_page_1)."""
    import fitz  # PyMuPDF
    with fitz.open(chemin) as doc:
        pages = doc.page_count
        texte = " ".join(doc[0].get_text().split())[:110] if pages else ""
    return pages, texte


def main():
    sources = SOURCES
    if len(sys.argv) > 1:  # test : python telecharger_corpus.py liste.txt (format famille;url)
        sources = {}
        for ligne in pathlib.Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
            if ";" in ligne:
                fam, u = ligne.split(";", 1)
                sources.setdefault(fam.strip(), []).append(u.strip())
    RACINE.mkdir(exist_ok=True)
    inventaire, rejets, vus = [], [], {}
    for famille, urls in sources.items():
        (RACINE / famille).mkdir(exist_ok=True)
        for i, url in enumerate(urls, 1):
            nom = f"{famille}_{i:02d}.pdf"
            chemin = RACINE / famille / nom
            try:
                if not chemin.exists():
                    data = telecharger(url)
                    if not data.startswith(b"%PDF"):
                        raise ValueError("ce n'est pas un PDF")
                    chemin.write_bytes(data)
                empreinte = hashlib.sha256(chemin.read_bytes()).hexdigest()
                if empreinte in vus:
                    chemin.unlink()
                    raise ValueError(f"doublon de {vus[empreinte]}")
                pages, debut = analyser(chemin)
                if pages < PAGES_MIN:
                    chemin.unlink()
                    raise ValueError(f"trop court ({pages} pages)")
                vus[empreinte] = nom
                inventaire.append({"fichier": f"{famille}/{nom}", "famille": famille, "pages": pages,
                                   "ko": chemin.stat().st_size // 1024, "debut_page_1": debut,
                                   "url": url})
                print(f"OK   {nom:22} {pages:4} pages  {debut[:60]}")
            except Exception as e:
                rejets.append((url, str(e)))
                print(f"SKIP {nom:22} {e}")
    with open(RACINE / "inventaire.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["fichier", "famille", "pages", "ko", "debut_page_1", "url"])
        w.writeheader()
        w.writerows(inventaire)
    print("\n=== RAPPORT ===")
    for fam in sources:
        docs = [d for d in inventaire if d["famille"] == fam]
        print(f"{fam:14}: {len(docs)} documents, {sum(d['pages'] for d in docs)} pages")
    print(f"Total : {len(inventaire)} documents valides, {len(rejets)} ignores.")
    if len(inventaire) < 30:
        print("ATTENTION : il faut 30 a 50 documents. Il en manque", 30 - len(inventaire))
    print("Inventaire :", RACINE / "inventaire.csv")


if __name__ == "__main__":
    main()

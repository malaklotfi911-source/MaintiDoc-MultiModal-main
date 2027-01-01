import pytest
from decouper_corpus import decouper, detecter_langue, detecter_version, nettoyer, traiter_pdf


def test_petit_texte_un_seul_chunk():
    assert decouper("Un texte court.") == ["Un texte court."]


def test_texte_long_coupe_avec_chevauchement():
    texte = " ".join(f"Phrase numero {i} du manuel." for i in range(200))
    c = decouper(texte, max_car=300, chevauchement=50)
    assert len(c) > 5 and all(len(x) <= 300 for x in c)
    assert " ".join(c).count("Phrase numero 100 ") >= 1          # rien n'est perdu
    assert all("Phrase numero 199" not in x for x in c[:-1])


def test_langue():
    assert detecter_langue("Le compresseur est arrete pour l'entretien de la pompe avec de l'huile") == "fr"
    assert detecter_langue("The pump must be stopped and the oil is not to be used for this") == "en"
    assert detecter_langue("xyz") == "inconnue"


@pytest.mark.parametrize("texte,attendu", [("Rev. E June 2018", "E"), ("SKS 15975343 (03.2025)", "03.2025"),
                                           ("rien ici", "inconnue"), ("Please review this manual", "inconnue"),
                                           ("REV H JUNE 2017", "H"), ("Revision 02", "02"), ("Edition 09/2010", "09/2010")])
def test_version(texte, attendu):
    assert detecter_version(texte) == attendu


def test_nettoyage_mots_coupes():
    assert nettoyer("main-\ntenance   du   joint") == "maintenance du joint"


def test_pdf_reel_metadonnees_et_tableau(tmp_path):
    import fitz
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Instruction manual Rev. C\nThe pump must be stopped before the maintenance of the oil seal.\n"
                   "Replace the seal every 4000 hours and check the oil level for this pump.")
    doc.new_page()  # page vide
    doc.save(str(tmp_path / "m.pdf"))
    chunks, vides = traiter_pdf(tmp_path / "m.pdf", "pompes")
    assert vides == 1
    c = chunks[0]
    assert c["doc"] == "m" and c["page"] == 1 and c["famille"] == "pompes"
    assert c["version"] == "C" and c["langue"] == "en" and c["acces"] == "public"
    assert c["chunk_id"] == "m_p001_00"

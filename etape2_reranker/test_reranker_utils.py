import math

import numpy as np
import pytest

from reranker_utils import (completer_negatifs, reclasser, choisir_chunks, chunk_utilisable, evaluer, filtre_question, groupe_document,
                            ic_bootstrap, ic_difference, mrr_at_k, ndcg_at_k, negatifs_difficiles,
                            nettoyer_question, prompt_question, recall_at_k, split_par_groupe)


# ----- groupes / split
def test_groupe_document():
    assert groupe_document("https://www.sullair.com/a.pdf") == "sullair.com"
    assert groupe_document("https://api.grundfos.com/literature/x.pdf") == "api.grundfos.com"


def fausses_docs():
    docs = {}
    for i in range(12):
        docs[f"pompes_{i:02d}"] = ("pompes", f"https://site{i % 6}.com/{i}.pdf")
    for i in range(12):
        docs[f"compresseurs_{i:02d}"] = ("compresseurs", f"https://marque{i % 5}.com/{i}.pdf")
    return docs


def test_split_aucun_groupe_partage():
    docs = fausses_docs()
    sp = split_par_groupe(docs)
    par_groupe = {}
    for nom, (_, url) in docs.items():
        par_groupe.setdefault(groupe_document(url), set()).add(sp[nom])
    assert all(len(s) == 1 for s in par_groupe.values())      # un fabricant = un seul split


def test_split_les_deux_familles_dans_test_et_reproductible():
    docs = fausses_docs()
    sp = split_par_groupe(docs, seed=1)
    for fam in ("pompes", "compresseurs"):
        assert any(sp[n] == "test" for n, (f, _) in docs.items() if f == fam)
        assert any(sp[n] == "train" for n, (f, _) in docs.items() if f == fam)
    assert sp == split_par_groupe(docs, seed=1)
    assert set(sp.values()) <= {"train", "val", "test"} and len(sp) == len(docs)


# ----- chunks
def mk(doc, page, texte=None, type_="texte", langue="en"):
    texte = texte or ("The oil filter must be replaced every 2000 hours of operation. " * 6)
    return {"chunk_id": f"{doc}_{page}", "doc": doc, "page": page, "type": type_, "langue": langue, "text": texte}


def test_chunk_utilisable():
    assert chunk_utilisable(mk("a", 1))
    assert not chunk_utilisable(mk("a", 1, type_="tableau"))
    assert not chunk_utilisable(mk("a", 1, langue="inconnue"))
    assert not chunk_utilisable(mk("a", 1, texte="short text"))
    assert not chunk_utilisable(mk("a", 1, texte="1234 5678 " * 60))
    assert not chunk_utilisable(mk("a", 1, texte="visit www.example.com for details " * 12))


def test_choisir_chunks_respecte_split_et_plafond():
    chunks = [mk("d1", p) for p in range(100)] + [mk("d2", p) for p in range(100)] + [mk("d3", p) for p in range(10)]
    splits = {"d1": "train", "d2": "train", "d3": "test"}
    ch = choisir_chunks(chunks, splits, {"train": 60, "test": 5}, max_par_doc=40)
    assert len(ch["train"]) == 60 and len(ch["test"]) == 5
    assert all(chunks[i]["doc"] in ("d1", "d2") for i in ch["train"])
    assert all(chunks[i]["doc"] == "d3" for i in ch["test"])
    docs = [chunks[i]["doc"] for i in ch["train"]]
    assert abs(docs.count("d1") - docs.count("d2")) <= 1          # tour de role


# ----- questions
def test_prompt_langue():
    assert "français" in prompt_question("x", "fr")[0]["content"]
    assert "English" in prompt_question("x", "en")[0]["content"]


def test_nettoyer_question():
    assert nettoyer_question('Question: "How often is the oil filter replaced?"\nExplication') == \
        "How often is the oil filter replaced?"
    assert nettoyer_question(None) == ""


TEXTE = "The oil filter must be replaced every 2000 hours of operation and the separator element every 4000 hours."


@pytest.mark.parametrize("q,ok,raison", [
    ("How often must the oil filter be changed?", True, "ok"),
    ("Filter?", False, "longueur"),
    ("How often must the oil filter be changed", False, "pas_une_question"),
    ("What does the text say about the filter?", False, "renvoie_a_l_extrait"),
    ("What is mentioned in this passage about filters?", False, "renvoie_a_l_extrait"),
    ("The oil filter must be replaced every 2000 hours of operation and the separator element?", False, "copie_de_l_extrait"),
    ("Why is the sky blue at noon today?", False, "sans_rapport"),
])
def test_filtre_question(q, ok, raison):
    assert filtre_question(q, TEXTE) == (ok, raison)


# ----- negatifs
def test_negatifs_exclut_positif_meme_page_et_doublons():
    emb = np.eye(6)
    emb[5] = emb[0]                                  # chunk 5 = doublon exact du positif (0)
    meta = [("a", 1), ("a", 1), ("b", 2), ("c", 3), ("d", 4), ("e", 5)]
    negs = negatifs_difficiles([0, 1, 5, 2, 3, 4], 0, emb, meta, k=2)
    assert negs == [2, 3]                            # 0 (positif), 1 (meme page), 5 (doublon) ecartes
    assert negatifs_difficiles([0, 1, 5, 2, 3, 4], 0, emb, meta, k=10) == [2, 3, 4]


# ----- metriques
def test_metriques_valeurs_connues():
    cls = ["a", "b", "c", "d"]
    assert ndcg_at_k(cls, "a", 5) == 1.0
    assert ndcg_at_k(cls, "b", 5) == pytest.approx(1 / math.log2(3))
    assert ndcg_at_k(cls, "d", 3) == 0.0             # au-dela de k
    assert ndcg_at_k(cls, "zzz", 5) == 0.0
    assert mrr_at_k(cls, "c", 10) == pytest.approx(1 / 3)
    assert mrr_at_k(cls, "d", 3) == 0.0
    assert recall_at_k(cls, "d", 4) == 1.0 and recall_at_k(cls, "d", 3) == 0.0


def test_evaluer_par_requete():
    r = evaluer([["a", "b"], ["b", "a"]], ["a", "a"])
    assert r["mrr@10"] == [1.0, 0.5]
    assert r["recall@30"] == [1.0, 1.0]


def test_ic_bootstrap_et_difference():
    m, bas, haut = ic_bootstrap([1.0] * 50 + [0.0] * 50)
    assert m == 0.5 and bas < 0.5 < haut and haut - bas < 0.25
    a = [0.2] * 100
    d, bas, haut = ic_difference(a, [0.6] * 100)
    assert d == pytest.approx(0.4) and bas > 0                       # amelioration nette
    rng = np.random.default_rng(0)
    bruit = rng.normal(0, 1, 200)
    _, bas, haut = ic_difference(bruit, bruit + rng.normal(0, 0.01, 200) * 0)
    assert bas <= 0 <= haut                                           # aucune difference : 0 dans l'intervalle


def test_reclasser():
    assert reclasser(["a", "b", "c"], [0.1, 0.9, 0.5]) == ["b", "c", "a"]
    assert reclasser(["a", "b"], [1.0, 1.0]) == ["a", "b"]           # egalite : ordre d'origine


def test_completer_negatifs():
    import random
    r = completer_negatifs([3, 4], 5, list(range(20)), 0, random.Random(0))
    assert len(r) == 5 and len(set(r)) == 5 and 0 not in r and r[:2] == [3, 4]
    assert completer_negatifs([1, 2, 3], 2, [0, 1], 0, random.Random(0)) == [1, 2]

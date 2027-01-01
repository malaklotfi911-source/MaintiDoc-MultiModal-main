"""Etape 2 - Fonctions pures (testees) pour le dataset et l'evaluation du reranker.

Tout ce qui est "logique" est ici (sans GPU ni reseau), pour pouvoir le tester avec pytest.
Le notebook Colab (reranker_colab.ipynb) n'a plus qu'a appeler ces fonctions.
"""
import json
import math
import random
import re
from urllib.parse import urlparse

import numpy as np


# ------------------------------------------------------------------ donnees
def charger_chunks(chemin):
    with open(chemin, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def groupe_document(url):
    """Groupe = site du fabricant. Evite qu'un meme manuel (ou une meme serie) soit en train ET en test."""
    hote = (urlparse(url).hostname or "inconnu").lower()
    return hote[4:] if hote.startswith("www.") else hote


def split_par_groupe(docs, seed=42, frac_test=0.18, frac_val=0.12):
    """docs : {nom_doc: (famille, url)}.  Renvoie {nom_doc: 'train'|'val'|'test'}.
    Decoupe par GROUPE (fabricant) et par famille : aucun fabricant n'est a la fois en train et en test."""
    rng = random.Random(seed)
    resultat = {}
    for famille in sorted({f for f, _ in docs.values()}):
        groupes = {}
        for nom, (fam, url) in docs.items():
            if fam == famille:
                groupes.setdefault(groupe_document(url), []).append(nom)
        cles = sorted(groupes)
        rng.shuffle(cles)
        total = sum(len(v) for v in groupes.values())
        cible_test, cible_val = max(1, round(total * frac_test)), max(1, round(total * frac_val))
        n_test = n_val = 0
        for g in cles:
            taille = len(groupes[g])
            if n_test < cible_test and (n_test + taille <= cible_test * 2):
                cible = "test"; n_test += taille
            elif n_val < cible_val and (n_val + taille <= cible_val * 2):
                cible = "val"; n_val += taille
            else:
                cible = "train"
            for nom in groupes[g]:
                resultat[nom] = cible
    return resultat


def chunk_utilisable(c):
    t = c["text"]
    if c["type"] != "texte" or not (300 <= len(t) <= 1000) or c["langue"] not in ("en", "fr"):
        return False
    lettres = sum(ch.isalpha() for ch in t)
    if lettres / len(t) < 0.65:                      # trop de chiffres/symboles (tables, codes)
        return False
    return not re.search(r"(?i)all rights reserved|tous droits r|www\.|http", t[:400])


def choisir_chunks(chunks, splits, n_par_split, max_par_doc=70, seed=42):
    """Echantillonne des chunks a questionner. n_par_split : {'train': 1100, 'val': 150, 'test': 300}"""
    rng = random.Random(seed)
    par_doc = {}
    for i, c in enumerate(chunks):
        if c["doc"] in splits and chunk_utilisable(c):
            par_doc.setdefault(c["doc"], []).append(i)
    choisis = {s: [] for s in n_par_split}
    for s, n in n_par_split.items():
        docs = [d for d in par_doc if splits[d] == s]
        pools = {d: rng.sample(par_doc[d], min(max_par_doc, len(par_doc[d]))) for d in docs}
        plat = []
        while any(pools.values()) and len(plat) < n:          # tour de role entre documents
            for d in docs:
                if pools[d] and len(plat) < n:
                    plat.append(pools[d].pop())
        choisis[s] = plat
    return choisis


# ---------------------------------------------------------------- questions
def prompt_question(texte, langue):
    if langue == "fr":
        consigne = ("Tu es technicien de maintenance. Lis cet extrait d'un manuel d'équipement. "
                    "Écris UNE seule question précise, en français, à laquelle cet extrait répond. "
                    "La question doit être compréhensible sans voir l'extrait (ne dis jamais « le texte » "
                    "ni « l'extrait »). Réponds uniquement par la question.")
    else:
        consigne = ("You are a maintenance technician. Read this excerpt from an equipment manual. "
                    "Write ONE precise question, in English, that this excerpt answers. "
                    "The question must make sense without seeing the excerpt (never say 'the text' or "
                    "'the passage'). Reply with the question only.")
    return [{"role": "user", "content": f"{consigne}\n\nExtrait :\n{texte}"}]


def nettoyer_question(brut):
    q = (brut or "").strip().split("\n")[0].strip()
    q = re.sub(r"^(question|q)\s*[:：]\s*", "", q, flags=re.I)
    return q.strip().strip('"«»“” ').strip()


_MOTS = re.compile(r"[a-zà-ÿ0-9]{3,}")
_VIDES = {"the", "and", "for", "with", "that", "this", "what", "how", "why", "when", "which", "does", "are", "you",
          "should", "must", "can", "not", "from", "into", "have", "has", "is", "les", "des", "une", "est", "pour",
          "que", "qui", "dans", "avec", "sur", "quel", "quelle", "quels", "quelles", "comment", "pourquoi", "doit",
          "faut", "par", "aux", "pas", "ces", "cet", "cette", "son", "ses"}
_REFERENCE = re.compile(r"(?i)\b(the|this) (passage|text|excerpt|extract)\b|\b(le|ce|cet) (passage|texte|extrait)\b|"
                        r"\bl'extrait\b|\bselon (le|ce) (texte|passage)\b|\baccording to the (text|passage)\b")


def filtre_question(q, texte_chunk):
    """Renvoie (ok, raison). Filtre automatique : longueur, forme, pas de copier-coller, pas de renvoi a 'l'extrait'."""
    mots = q.split()
    if not (5 <= len(mots) <= 30):
        return False, "longueur"
    if not q.endswith("?"):
        return False, "pas_une_question"
    if _REFERENCE.search(q):
        return False, "renvoie_a_l_extrait"
    mq = set(_MOTS.findall(q.lower())) - _VIDES
    mc = set(_MOTS.findall(texte_chunk.lower()))
    if not mq:
        return False, "vide"
    recouvrement = len(mq & mc) / len(mq)
    if recouvrement > 0.9:
        return False, "copie_de_l_extrait"
    if recouvrement < 0.15:
        return False, "sans_rapport"
    return True, "ok"


# ----------------------------------------------------------------- negatifs
def negatifs_difficiles(classement, idx_pos, emb, meta, k=7, seuil_doublon=0.92):
    """classement : indices de chunks tries par la recherche. On prend les k premiers qui ne sont PAS :
       - le positif, - sur la meme page du meme document (peut aussi repondre),
       - quasi identiques au positif (cosine > seuil : manuels de la meme serie, texte repete)."""
    doc_p, page_p = meta[idx_pos]
    negs = []
    for j in classement:
        if j == idx_pos or meta[j] == (doc_p, page_p):
            continue
        if float(emb[j] @ emb[idx_pos]) > seuil_doublon:
            continue
        negs.append(int(j))
        if len(negs) == k:
            break
    return negs


# ------------------------------------------------------------------ metriques
def rang(classement_ids, id_pertinent):
    try:
        return classement_ids.index(id_pertinent) + 1
    except ValueError:
        return None


def ndcg_at_k(classement_ids, id_pertinent, k=5):
    r = rang(classement_ids, id_pertinent)
    return 1.0 / math.log2(r + 1) if r and r <= k else 0.0     # 1 seul document pertinent : DCG ideal = 1


def mrr_at_k(classement_ids, id_pertinent, k=10):
    r = rang(classement_ids, id_pertinent)
    return 1.0 / r if r and r <= k else 0.0


def recall_at_k(classement_ids, id_pertinent, k=30):
    r = rang(classement_ids, id_pertinent)
    return 1.0 if r and r <= k else 0.0


def evaluer(classements, pertinents):
    """Renvoie les scores PAR REQUETE (pour pouvoir calculer un intervalle de confiance)."""
    return {"ndcg@5": [ndcg_at_k(c, p, 5) for c, p in zip(classements, pertinents)],
            "mrr@10": [mrr_at_k(c, p, 10) for c, p in zip(classements, pertinents)],
            "recall@30": [recall_at_k(c, p, 30) for c, p in zip(classements, pertinents)]}


def ic_bootstrap(valeurs, n=2000, seed=0, alpha=0.05):
    v = np.asarray(valeurs, dtype=float)
    rng = np.random.default_rng(seed)
    moyennes = rng.choice(v, size=(n, len(v)), replace=True).mean(axis=1)
    return float(v.mean()), float(np.quantile(moyennes, alpha / 2)), float(np.quantile(moyennes, 1 - alpha / 2))


def ic_difference(a, b, n=2000, seed=0, alpha=0.05):
    """Difference moyenne b - a (memes requetes) avec intervalle bootstrap. Si l'intervalle contient 0, rien n'est prouve."""
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    return ic_bootstrap(d, n, seed, alpha)


# ------------------------------------------------------- aides pour le notebook
def reclasser(ids_candidats, scores):
    """Trie les candidats du meilleur score au moins bon (egalite : l'ordre d'origine est garde)."""
    ordre = sorted(range(len(ids_candidats)), key=lambda i: (-float(scores[i]), i))
    return [ids_candidats[i] for i in ordre]


def completer_negatifs(negs, n, pool, idx_pos, rng):
    """Complete avec des negatifs aleatoires (du pool du meme split) pour avoir exactement n negatifs."""
    negs = list(negs)
    essais = 0
    while len(negs) < n and essais < 1000:
        j = rng.choice(pool)
        if j != idx_pos and j not in negs:
            negs.append(j)
        essais += 1
    return negs[:n]

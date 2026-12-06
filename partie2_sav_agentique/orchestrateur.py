"""Etape 7 - Graphe principal : orchestrateur + agent depanneur + agent verificateur.

START -> orchestrateur -> depanneur et/ou verificateur -> synthese (orchestrateur) -> END
"""
import operator
import re
from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from garantie import verifier_garantie
from sav_graph import build_depanneur, build_verificateur, get_mcp_tools, make_llm

ROUTER_PROMPT = """Tu es l'agent orchestrateur d'un service apres-vente.
Classe la demande de l'utilisateur avec UN seul mot :
- garantie : la demande porte seulement sur la garantie ou un numero de serie (SN-...)
- depanneur : la demande porte sur le fonctionnement, une panne, une procedure ou une information du document
- les_deux : la demande porte a la fois sur la garantie et sur une aide technique
Reponds uniquement par ce mot."""


class SavState(TypedDict, total=False):
    question: str
    route: str                                  # depanneur | verificateur | les_deux
    rapports: Annotated[list, operator.add]     # (titre, texte) de chaque agent
    outils: Annotated[list, operator.add]
    sources: Annotated[list, operator.add]
    images: Annotated[list, operator.add]
    reponse: str


def _texte(contenu):
    """Le contenu d'un message peut etre un texte ou une liste de blocs."""
    if isinstance(contenu, str):
        return contenu
    return "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in contenu)


def _sans_doublons(liste):
    vus, resultat = set(), []
    for x in liste:
        cle = str(x)
        if cle not in vus:
            vus.add(cle)
            resultat.append(x)
    return resultat


def _partie_technique(question):
    """Enleve de la demande les morceaux qui parlent de garantie ou de numero de serie."""
    morceaux = re.split(r"\s*(?:[:;,?.]|\bet\b)\s*", question)
    gardes = [m for m in morceaux
              if m.strip() and not re.search(r"garantie|\bsn-\d+", m, re.IGNORECASE)]
    return ", ".join(gardes) or question


def _dernier_outil(messages):
    """Texte du dernier resultat d'outil (sert de secours si le modele ne repond pas)."""
    for m in reversed(messages):
        if isinstance(m, ToolMessage):
            return _texte(m.content).strip()
    return ""


def _analyser(texte):
    """Extrait les sources [fichier.pdf p.N] et les images d'un resultat d'outil."""
    sources = re.findall(r"\[([^\[\]]+?\.pdf p\.\d+)\]", texte)
    images = [{"path": c.strip(), "ref": r.strip()}
              for c, r in re.findall(r"IMAGE: (.+?) \| (.+)", texte)]
    return sources, images


def _extraire(messages):
    """Recupere les appels d'outils, les sources et les images d'un agent."""
    outils, sources, images = [], [], []
    for m in messages:
        for appel in getattr(m, "tool_calls", None) or []:
            outils.append(f"{appel['name']}({appel['args']})")
        if isinstance(m, ToolMessage):
            s, i = _analyser(_texte(m.content))
            sources += s
            images += i
    return outils, _sans_doublons(sources), images


async def build_sav(llm=None):
    """Construit le graphe complet du SAV."""
    llm = llm or make_llm()
    agent_depanneur = await build_depanneur(llm)
    agent_verificateur = build_verificateur(llm)
    outil_rag = (await get_mcp_tools())[0]  # rag_multimodal, pour le filet de securite

    async def orchestrateur(state: SavState):
        question = state["question"]
        sortie = await llm.ainvoke([SystemMessage(ROUTER_PROMPT), HumanMessage(question)])
        choix = _texte(sortie.content).strip().lower()
        q = question.lower()
        mot_garantie = "garantie" in q or re.search(r"\bsn-\d+", q) is not None
        if not mot_garantie:
            route = "depanneur"          # pas de garantie dans la demande
        elif "depanneur" in choix or "deux" in choix:
            route = "les_deux"           # garantie + aide technique
        else:
            route = "verificateur"       # garantie seule
        return {"route": route}

    async def depanneur(state: SavState):
        question = state["question"]
        if state["route"] == "les_deux":  # le depanneur ne traite que la partie technique
            question = _partie_technique(question)
        res = await agent_depanneur.ainvoke({"messages": [("user", question)]})
        texte = _texte(res["messages"][-1].content).strip()
        outils, sources, images = _extraire(res["messages"])
        if not outils:  # le modele a oublie l'outil : on lance la recherche nous-memes
            brut = _texte(await outil_rag.ainvoke({"question": question}))
            outils = [f"rag_multimodal({{'question': {question!r}}})"]
            s, images = _analyser(brut)
            sources = _sans_doublons(s)
            res["messages"] = res["messages"] + [ToolMessage(brut, tool_call_id="secours")]
        if not texte:  # le modele n'a rien ecrit : on montre les passages trouves
            passages = _dernier_outil(res["messages"]).split("=== IMAGES TROUVEES ===")[0]
            texte = "Voici les passages les plus proches trouvés dans le document :\n\n" + passages
        if sources and "p." not in texte:
            texte += "\n\nSources : " + ", ".join(f"[{s}]" for s in sources[:3])
        return {"rapports": [("Depannage", texte)], "outils": outils,
                "sources": sources, "images": images}

    async def verificateur(state: SavState):
        # on ne garde que la partie garantie de la demande
        sn = re.search(r"sn-\d+", state["question"], re.IGNORECASE)
        question = (f"Le distributeur {sn.group(0).upper()} est-il encore sous garantie ?"
                    if sn else state["question"])
        res = await agent_verificateur.ainvoke({"messages": [("user", question)]})
        texte = _texte(res["messages"][-1].content).strip()
        outils, _, _ = _extraire(res["messages"])
        if not outils and sn:  # le modele a oublie l'outil : on l'appelle nous-memes
            numero = sn.group(0).upper()
            texte = verifier_garantie.invoke({"numero_serie": numero})
            outils = [f"verifier_garantie({{'numero_serie': '{numero}'}})"]
        elif not texte:
            texte = _dernier_outil(res["messages"]) or "Je n'ai pas pu verifier la garantie."
        return {"rapports": [("Garantie", texte)], "outils": outils}

    async def synthese(state: SavState):
        """L'orchestrateur assemble la reponse finale a partir des rapports."""
        rapports = dict(state["rapports"])
        if len(rapports) == 1:
            return {"reponse": next(iter(rapports.values()))}
        return {"reponse": f"**Garantie** : {rapports['Garantie']}\n\n"
                           f"**Depannage** : {rapports['Depannage']}"}

    def apres_orchestrateur(state: SavState):
        return "verificateur" if state["route"] == "verificateur" else "depanneur"

    def apres_depanneur(state: SavState):
        return "verificateur" if state["route"] == "les_deux" else "synthese"

    g = StateGraph(SavState)
    g.add_node("orchestrateur", orchestrateur)
    g.add_node("depanneur", depanneur)
    g.add_node("verificateur", verificateur)
    g.add_node("synthese", synthese)
    g.add_edge(START, "orchestrateur")
    g.add_conditional_edges("orchestrateur", apres_orchestrateur,
                            {"depanneur": "depanneur", "verificateur": "verificateur"})
    g.add_conditional_edges("depanneur", apres_depanneur,
                            {"verificateur": "verificateur", "synthese": "synthese"})
    g.add_edge("verificateur", "synthese")
    g.add_edge("synthese", END)
    return g.compile()


async def ask_sav(app, question):
    """Pose une question au SAV et renvoie un dictionnaire de resultats."""
    etat = await app.ainvoke({"question": question, "rapports": [], "outils": [],
                              "sources": [], "images": []})
    return {"reponse": etat["reponse"], "route": etat["route"],
            "outils": etat["outils"], "sources": etat["sources"],
            "images": _sans_doublons(etat["images"])}
from langchain.agents import create_agent
from langchain_ollama import ChatOllama
import config as C
from tools import TOOLS, recuperer_contexte

SYSTEM = """Tu es MaintiDoc, assistant documentaire pour techniciens de maintenance.
Règles :
- Réponds UNIQUEMENT à partir des résultats des outils de recherche. Appelle-les avant de répondre.
- Choisis l'outil adapté : texte (rechercher_texte), tableaux/valeurs (rechercher_tableaux),
  schémas (rechercher_figures, rechercher_images_clip). Tu peux en enchaîner plusieurs
  et reformuler la requête si le premier résultat est insuffisant.
- Pour une question sur un nombre ou une valeur, appelle d'abord rechercher_tableaux ET rechercher_texte, puis réponds.
- Si tu trouves l'information, réponds directement et clairement, en UN SEUL paragraphe, sans aucune mise en garde ni renvoi à un technicien.
- Si et seulement si aucun résultat ne contient l'information, dis-le clairement ; n'invente rien.
- Ne mentionne un technicien habilité que si la question porte sur une action dangereuse sur un équipement.
- Réponds TOUJOURS en français, même si les passages retrouvés sont en anglais.
- Termine ta réponse par les références utilisées : le vrai nom du fichier et le vrai numéro de page, par exemple [attention is all you need.pdf p.5]."""


def build_agent():
    llm = ChatOllama(model=C.LLM_MODEL, temperature=0)
    return create_agent(llm, TOOLS, system_prompt=SYSTEM)


def ask_agent(agent, history: list[dict], question: str):
    """Retourne (réponse, liste des outils appelés sous forme de texte)."""
    msgs = history + [{"role": "user", "content": question}]
    out = agent.invoke({"messages": msgs})
    calls = []
    for m in out["messages"]:
        for tc in getattr(m, "tool_calls", None) or []:
            args = ", ".join(f'{k}="{v}"' for k, v in tc["args"].items())
            calls.append(f"{tc['name']}({args})")
    return out["messages"][-1].content, calls


def ask_rag(history: list[dict], question: str):
    """RAG simple : une seule recherche, puis génération (sans choix d'outils)."""
    ctx = recuperer_contexte(question)
    llm = ChatOllama(model=C.LLM_MODEL, temperature=0)
    msgs = [{"role": "system", "content": SYSTEM.split("Règles :")[0] +
             "Réponds UNIQUEMENT à partir du contexte ci-dessous, en français même si le contexte "
             "est en anglais. Cite [fichier p.N] et dis-le si l'information est absente."
             "\n\nCONTEXTE :\n" + ctx}]
    msgs += history + [{"role": "user", "content": question}]
    return llm.invoke(msgs).content, []
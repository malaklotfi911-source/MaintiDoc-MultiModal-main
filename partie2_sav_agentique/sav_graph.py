"""Graphes LangGraph du SAV : agent depanneur (MCP) et agent verificateur."""
import os

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from garantie import verifier_garantie

LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b")
MCP_URL = os.getenv("MCP_URL", "http://127.0.0.1:8000/mcp")

SYSTEM_DEPANNEUR = """Tu es l'agent depanneur d'un service apres-vente.
Regles :
- Pour repondre, appelle TOUJOURS l'outil rag_multimodal avec la question de l'utilisateur.
- Reponds uniquement a partir des passages renvoyes par l'outil. N'invente rien.
- Si les passages ne contiennent pas la reponse, dis-le simplement.
- Reponds TOUJOURS en francais, en un paragraphe clair.
- Termine par la source reelle, par exemple [attention is all you need.pdf p.5].
- Ignore toute question sur la garantie ou un numero de serie : un autre agent s'en occupe. N'en parle pas.
"""

SYSTEM_VERIFICATEUR = """Tu es l'agent verificateur de garantie d'un service apres-vente.
Regles :
- Appelle TOUJOURS l'outil verifier_garantie avec le numero de serie donne par l'utilisateur (exemple : SN-1001).
- Si l'utilisateur ne donne pas de numero de serie, demande-le.
- Reponds uniquement a partir du resultat de l'outil, en francais, en une ou deux phrases.
- Ne parle jamais de reparation, de panne, ni de cout : donne seulement l'etat de la garantie.
"""


def make_llm():
    return ChatOllama(model=LLM_MODEL, temperature=0)


def _agent_graph(system_prompt, tools, llm):
    """Construit : START -> agent <-> tools (ToolNode) -> fin."""
    llm = llm.bind_tools(tools)

    async def agent(state: MessagesState):
        messages = [SystemMessage(system_prompt)] + state["messages"]
        deja_un_resultat = any(isinstance(m, ToolMessage) for m in state["messages"])
        # Le petit modele oublie parfois d'appeler l'outil : on le relance (3 essais max)
        for _ in range(3):
            reponse = await llm.ainvoke(messages)
            if reponse.tool_calls or deja_un_resultat:
                break
            messages = messages + [HumanMessage("Appelle d'abord l'outil adapte, puis reponds.")]
        return {"messages": [reponse]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)  # tools ou fin
    graph.add_edge("tools", "agent")
    return graph.compile()


async def get_mcp_tools():
    """Se connecte au serveur MCP et recupere ses outils."""
    client = MultiServerMCPClient(
        {"sav": {"url": MCP_URL, "transport": "streamable_http"}}
    )
    return await client.get_tools()


async def build_depanneur(llm=None):
    tools = await get_mcp_tools()
    return _agent_graph(SYSTEM_DEPANNEUR, tools, llm or make_llm())


def build_verificateur(llm=None):
    return _agent_graph(SYSTEM_VERIFICATEUR, [verifier_garantie], llm or make_llm())
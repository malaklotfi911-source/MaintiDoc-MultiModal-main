"""Etape 5 - Agent depanneur (LangGraph + outil RAG multimodal via MCP)."""
import os

from langchain_core.messages import SystemMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b")
MCP_URL = os.getenv("MCP_URL", "http://127.0.0.1:8000/mcp")

SYSTEM_DEPANNEUR = """Tu es l'agent depanneur d'un service apres-vente.
Regles :
- Pour repondre, appelle TOUJOURS l'outil rag_multimodal avec la question de l'utilisateur.
- Reponds uniquement a partir des passages renvoyes par l'outil. N'invente rien.
- Si les passages ne contiennent pas la reponse, dis-le simplement.
- Reponds TOUJOURS en francais, en un paragraphe clair.
- Termine par la source reelle, par exemple [attention is all you need.pdf p.5].
"""


async def get_mcp_tools():
    """Se connecte au serveur MCP et recupere ses outils."""
    client = MultiServerMCPClient(
        {"sav": {"url": MCP_URL, "transport": "streamable_http"}}
    )
    return await client.get_tools()


def make_llm():
    return ChatOllama(model=LLM_MODEL, temperature=0)


async def build_depanneur(llm=None):
    """Graphe : START -> depanneur <-> tools (ToolNode MCP) -> END."""
    tools = await get_mcp_tools()
    llm = (llm or make_llm()).bind_tools(tools)

    async def depanneur(state: MessagesState):
        messages = [SystemMessage(SYSTEM_DEPANNEUR)] + state["messages"]
        reponse = await llm.ainvoke(messages)
        return {"messages": [reponse]}

    graph = StateGraph(MessagesState)
    graph.add_node("depanneur", depanneur)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "depanneur")
    graph.add_conditional_edges("depanneur", tools_condition)  # tools ou END
    graph.add_edge("tools", "depanneur")
    return graph.compile()
import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient


async def main():
    client = MultiServerMCPClient(
        {"sav": {"url": "http://127.0.0.1:8000/mcp", "transport": "streamable_http"}}
    )
    tools = await client.get_tools()
    print("Outils MCP disponibles :", [t.name for t in tools])
    resultat = await tools[0].ainvoke({"question": "What is multi-head attention?"})
    print(resultat[0]["text"][:1500])


asyncio.run(main())
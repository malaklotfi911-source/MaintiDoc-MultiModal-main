import asyncio

from sav_graph import build_verificateur


async def main():
    graph = build_verificateur()
    for question in ["Mon distributeur SN-1001 est-il encore sous garantie ?",
                     "Et le SN-1002 ?"]:
        print("Question :", question)
        resultat = await graph.ainvoke({"messages": [("user", question)]})
        for m in resultat["messages"]:
            for appel in getattr(m, "tool_calls", None) or []:
                print("Outil appele :", appel["name"], appel["args"])
        print("Reponse :", resultat["messages"][-1].content, "\n")


asyncio.run(main())
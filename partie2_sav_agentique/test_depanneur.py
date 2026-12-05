import asyncio

from sav_graph import build_depanneur


async def main():
    graph = await build_depanneur()
    question = "Combien de tetes d'attention le Transformer utilise-t-il ?"
    print("Question :", question)
    resultat = await graph.ainvoke({"messages": [("user", question)]})
    for m in resultat["messages"]:
        for appel in getattr(m, "tool_calls", None) or []:
            print("Outil appele :", appel["name"], appel["args"])
    print("\nReponse :", resultat["messages"][-1].content)


asyncio.run(main())
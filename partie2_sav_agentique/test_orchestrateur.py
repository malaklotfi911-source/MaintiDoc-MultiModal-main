import asyncio

from orchestrateur import ask_sav, build_sav

QUESTIONS = [
    "Mon distributeur SN-1001 est-il encore sous garantie ?",
    "Combien de tetes d'attention le Transformer utilise-t-il ?",
    "Mon SN-1002 est en panne : est-il sous garantie et que dit le document sur la multi-head attention ?",
]


async def main():
    app = await build_sav()
    for q in QUESTIONS:
        print("=" * 70)
        print("Question :", q)
        r = await ask_sav(app, q)
        print("Route :", r["route"])
        for o in r["outils"]:
            print("Outil appele :", o)
        print("Reponse :", r["reponse"])
        for im in r["images"]:
            print("Image :", im["ref"])


asyncio.run(main())
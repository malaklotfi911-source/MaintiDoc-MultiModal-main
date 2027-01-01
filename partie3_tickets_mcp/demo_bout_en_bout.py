"""Demonstration de bout en bout (L3.6) : consulter l'historique, proposer un ticket,
demander l'approbation, creer le ticket seulement apres un "oui".

Deux modes :
  python demo_bout_en_bout.py            -> sans reseau (service local)
  python demo_bout_en_bout.py --mcp      -> via le serveur MCP (lancer d'abord mcp_maintenance_server.py)
"""
import sys
import uuid

from service_maintenance import DEMO_KEYS, default_service
from workflow_tickets import (ClientLocal, ClientMCPHttp, build_workflow, decider, demarrer,
                              redacteur_simple)


def main():
    service = default_service()  # meme base que le serveur MCP (maintenance.db)
    user_id, api_key = "tech_amine", DEMO_KEYS["tech_amine"]
    client = (ClientMCPHttp("http://127.0.0.1:8001/mcp", api_key) if "--mcp" in sys.argv
              else ClientLocal(service, api_key))
    graph = build_workflow(client, service.issue_approval_token, redacteur_simple)

    equipement = input("Equipement (ex. EQ-1001) : ").strip() or "EQ-1001"
    demande = input("Decris le probleme : ").strip()
    thread = uuid.uuid4().hex

    infos = demarrer(graph, thread, user_id, equipement, demande)
    print("\n--- HISTORIQUE RECENT ---")
    for e in client.get_equipment_history(equipement)[:3]:
        print(f"  {e['date']} : {e['event']}")
    print("--- TICKETS OUVERTS ---")
    print("  " + (", ".join(f"{t['ticket_id']} ({t['title']})" for t in infos["tickets_ouverts"]) or "aucun"))
    print("--- BROUILLON A APPROUVER ---")
    print("  Titre       :", infos["brouillon"]["title"])
    print("  Description :", infos["brouillon"]["description"])

    reponse = input("\nApprouver ce ticket ? (oui/non) : ").strip().lower()
    final = decider(graph, thread, user_id, reponse in ("o", "oui", "y", "yes"))
    print("\n" + final["message"])


if __name__ == "__main__":
    main()

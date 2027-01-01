"""Etape 3 - Serveur MCP du service de maintenance (simule).

Lancement :  python mcp_maintenance_server.py
Ecoute sur   http://127.0.0.1:8001/mcp   (Streamable HTTP)

Outils exposes (exactement ceux de la feuille de route) :
  - get_equipment_history(equipment_id)
  - get_open_tickets(equipment_id)
  - create_ticket(equipment_id, title, description, approval_token)

L'utilisateur est identifie par sa cle API, envoyee dans l'en-tete
"Authorization: Bearer <cle>". Les droits sont verifies ICI, cote serveur.
Aucun outil ne permet de delivrer un jeton d'approbation.
"""
import json
import os

from mcp.server.fastmcp import Context, FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from service_maintenance import ServiceError, default_service

mcp = FastMCP("maintenance",
              host=os.getenv("MAINTENANCE_HOST", "127.0.0.1"),
              port=int(os.getenv("MAINTENANCE_PORT", "8001")))

_service = None


def service():
    global _service
    if _service is None:
        _service = default_service()
    return _service


def _api_key(ctx: Context):
    """Cle API : en-tete HTTP Authorization ; a defaut variable MAINTENANCE_API_KEY (mode local)."""
    try:
        request = ctx.request_context.request
        if request is not None:
            header = request.headers.get("authorization", "")
            if header.lower().startswith("bearer "):
                return header[7:].strip()
    except Exception:
        pass
    return os.getenv("MAINTENANCE_API_KEY")


def _run(ctx: Context, action):
    try:
        user_id = service().authenticate(_api_key(ctx))
        return json.dumps(action(user_id), ensure_ascii=False)
    except ServiceError as e:
        raise ToolError(f"{e.code}: {e}")


@mcp.tool()
def get_equipment_history(equipment_id: str, ctx: Context) -> str:
    """Historique des interventions d'un equipement (reserve aux equipements autorises)."""
    return _run(ctx, lambda uid: service().get_equipment_history(uid, equipment_id))


@mcp.tool()
def get_open_tickets(equipment_id: str, ctx: Context) -> str:
    """Tickets ouverts d'un equipement (reserve aux equipements autorises)."""
    return _run(ctx, lambda uid: service().get_open_tickets(uid, equipment_id))


@mcp.tool()
def create_ticket(equipment_id: str, title: str, description: str,
                  approval_token: str, ctx: Context) -> str:
    """Cree un ticket. Exige un jeton d'approbation humaine lie au contenu exact
    (titre + description) et a l'utilisateur. Idempotent : pas de doublon."""
    return _run(ctx, lambda uid: service().create_ticket(
        uid, equipment_id, title, description, approval_token))


if __name__ == "__main__":
    service()  # echoue tout de suite si le secret d'approbation est absent
    print("Serveur MCP de maintenance sur http://%s:%s/mcp" % (mcp.settings.host, mcp.settings.port))
    mcp.run(transport="streamable-http")

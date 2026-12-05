"""Etape 6 - Outil de verification de garantie (@tool local)."""
from datetime import date, datetime

from langchain_core.tools import tool

# Petite base de demonstration : numero de serie -> achat et duree de garantie
GARANTIES = {
    "SN-1001": {"produit": "Distributeur DX-200", "date_achat": "2025-03-15", "duree_mois": 24},
    "SN-1002": {"produit": "Distributeur DX-200", "date_achat": "2023-01-10", "duree_mois": 24},
    "SN-2001": {"produit": "Distributeur DX-500", "date_achat": "2026-06-01", "duree_mois": 36},
}


def _ajouter_mois(d: date, mois: int) -> date:
    total = d.year * 12 + (d.month - 1) + mois
    annee, m = divmod(total, 12)
    jour = min(d.day, 28)  # evite les problemes de fin de mois
    return date(annee, m + 1, jour)


@tool
def verifier_garantie(numero_serie: str) -> str:
    """Verifie si un distributeur est encore sous garantie a partir de son
    numero de serie (exemple : SN-1001)."""
    cle = numero_serie.strip().upper()
    info = GARANTIES.get(cle)
    if info is None:
        connus = ", ".join(GARANTIES)
        return f"Numero de serie {cle} inconnu. Numeros connus : {connus}."
    achat = datetime.strptime(info["date_achat"], "%Y-%m-%d").date()
    fin = _ajouter_mois(achat, info["duree_mois"])
    reste = (fin - date.today()).days
    base = (f"{info['produit']} ({cle}), achete le {achat:%d/%m/%Y}, "
            f"garantie de {info['duree_mois']} mois, fin le {fin:%d/%m/%Y}.")
    if reste >= 0:
        return f"GARANTIE VALIDE. {base} Il reste {reste} jours."
    return f"GARANTIE EXPIREE. {base} Expiree depuis {-reste} jours."
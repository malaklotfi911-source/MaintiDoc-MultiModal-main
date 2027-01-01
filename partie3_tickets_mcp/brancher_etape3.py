"""Ajoute le 6eme mode "Creer un ticket (approbation humaine)" dans app.py.
Lancer UNE fois depuis le dossier du projet :  python partie3_tickets_mcp\\brancher_etape3.py
Le script est sans danger : il refuse de rien faire si le mode existe deja."""
import pathlib
import sys

app = pathlib.Path(__file__).resolve().parent.parent / "app.py"
src = app.read_text(encoding="utf-8")
if "MODE_TICKETS" in src:
    print("Deja fait : app.py contient deja le mode tickets.")
    sys.exit(0)

regles = [
    ('MODE_FACT = "Extraire une facture (modèle multimodal fine-tuné)"\n',
     'MODE_FACT = "Extraire une facture (modèle multimodal fine-tuné)"\n\n'
     '# --- Étape 3 : tickets avec approbation humaine (MCP + LangGraph) ---\n'
     'sys.path.insert(0, str(pathlib.Path(__file__).parent / "partie3_tickets_mcp"))\n'
     'MODE_TICKETS = "Créer un ticket (approbation humaine)"\n'),
    ('["Agent LangChain", "RAG simple", MODE_SAV, MODE_FT, MODE_FACT]',
     '["Agent LangChain", "RAG simple", MODE_SAV, MODE_FT, MODE_FACT, MODE_TICKETS]'),
    ('if mode == MODE_FT:\n    st.info(',
     'if mode == MODE_TICKETS:\n'
     '    from ui_tickets import render_tickets_mode\n'
     '    render_tickets_mode()\n'
     '    st.stop()\n\n'
     'if mode == MODE_FT:\n    st.info('),
]
for ancien, nouveau in regles:
    if src.count(ancien) != 1:
        print("STOP : je ne retrouve pas ce morceau dans app.py (il a peut-etre change) :")
        print(ancien)
        print("Rien n'a ete modifie.")
        sys.exit(1)
    src = src.replace(ancien, nouveau)

app.write_text(src, encoding="utf-8")
print("OK : le mode 'Creer un ticket (approbation humaine)' est ajoute dans app.py.")

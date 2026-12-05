# Partie 2 — Service après-vente agentique (LangChain · LangGraph · MCP)

Activité pratique n°5 : un assistant de SAV composé de plusieurs agents qui répondent
aux questions sur un document PDF (texte + images) et vérifient la garantie d'un produit.

## Architecture

```mermaid
flowchart TD
    S([START]) --> O["Agent orchestrateur"]
    O -->|question technique| D["Agent dépanneur"]
    O -->|garantie| V["Agent vérificateur de garantie"]
    D -->|question mixte| V
    D <--> TN["ToolNode"]
    TN <-->|MCP Streamable HTTP| M["Serveur MCP"]
    M --> R["RAG multimodal (@tool)"]
    R --> C[("ChromaDB : texte + images")]
    V <--> T2["Outil verifier_garantie (@tool)"]
    D --> F["Orchestrateur : réponse finale"]
    V --> F
    F --> E([END])
```

- **Orchestrateur** : analyse la demande et la route vers le bon agent (ou les deux).
- **Agent dépanneur** : appelle l'outil `rag_multimodal` exposé par le **serveur MCP**
  (recherche dans le texte avec BGE-M3 et dans les images avec CLIP, stockés dans ChromaDB).
- **Agent vérificateur** : outil local `@tool` qui vérifie la garantie à partir du numéro de série.
- **Modèles** : LLM `qwen2.5:3b` via Ollama ; VLM `qwen2.5vl:3b` pour décrire une photo jointe.
- Des filets de sécurité dans le code appellent l'outil à la place du modèle quand le petit
  modèle l'oublie.

## Fichiers

| Fichier | Rôle |
|---|---|
| `ingest_chroma.py` | Extrait le texte et les images du PDF et les indexe dans ChromaDB |
| `rag_server.py` | Serveur MCP (Streamable HTTP) exposant l'outil `rag_multimodal` |
| `garantie.py` | Outil `@tool` de vérification de garantie |
| `sav_graph.py` | Graphes LangGraph de l'agent dépanneur et de l'agent vérificateur |
| `orchestrateur.py` | Graphe principal (orchestrateur, routage, réponse finale) |
| `app_sav.py` | Interface Streamlit (question, photo, outils appelés, sources) |
| `test_*.py` | Scripts de test de chaque étape |
| `attention is all you need.pdf` | Document de test |

## Installation

Prérequis : Python 3.12, [Ollama](https://ollama.com).

```bash
ollama pull qwen2.5:3b
ollama pull qwen2.5vl:3b
pip install -r requirements.txt
```

## Lancement

Depuis le dossier `partie2_sav_agentique` :

1. Indexer le PDF (une seule fois) :
   ```bash
   python ingest_chroma.py "attention is all you need.pdf"
   ```
2. Terminal 1 — démarrer le serveur MCP (laisser ouvert) :
   ```bash
   python rag_server.py
   ```
3. Terminal 2 — lancer l'interface :
   ```bash
   streamlit run app_sav.py
   ```

## Exemples de tests

| Question | Agent | Résultat |
|---|---|---|
| Mon distributeur SN-1001 est-il encore sous garantie ? | vérificateur | Garantie valide, fin le 15/03/2027 |
| Combien de têtes d'attention le Transformer utilise-t-il ? | dépanneur | h = 8, source `[attention is all you need.pdf p.4]`, figure 1 affichée |
| Mon SN-1002 est en panne : est-il sous garantie et que dit le document sur la multi-head attention ? | les deux | Garantie expirée + explication de la multi-head attention |

## Limites

- Le modèle `qwen2.5:3b` est petit : il oublie parfois d'appeler un outil (d'où les relances et filets de sécurité).
- La base de garanties est une petite base de démonstration (`garantie.py`).
- Les figures sont retrouvées par similarité CLIP (texte → image), sans description textuelle automatique.

## Historique

Le développement a été fait étape par étape, chaque étape correspondant à un commit :
indexation ChromaDB → serveur MCP → agent dépanneur → agent vérificateur → orchestrateur → interface Streamlit.
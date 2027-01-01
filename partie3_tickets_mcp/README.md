# Étape 3 : tickets de maintenance avec approbation humaine (MCP + LangGraph)

Ce dossier répond à l'**Étape 3** de la feuille de route du Pr Youssfi.

## L'idée en 4 phrases
1. Un serveur **MCP** donne 3 outils : `get_equipment_history`, `get_open_tickets`, `create_ticket`.
2. Un graphe **LangGraph** lit l'historique, écrit un brouillon de ticket, puis **s'arrête**.
3. Un **humain** doit dire « oui ». Sans ce « oui », aucun ticket n'est créé.
4. Le « oui » donne un **jeton signé**, lié à ce ticket exact et à cet utilisateur.

## Les fichiers
| Fichier | Rôle |
|---|---|
| `service_maintenance.py` | Le service : droits, jeton, base SQLite, idempotence, audit |
| `mcp_maintenance_server.py` | Serveur MCP (port 8001) |
| `workflow_tickets.py` | Graphe LangGraph + client MCP + brouillon Pydantic |
| `demo_bout_en_bout.py` | Démo en ligne de commande |
| `ui_tickets.py` | Interface Streamlit (6ème mode de l'application) |
| `brancher_etape3.py` | Ajoute le 6ème mode dans `app.py` (à lancer une fois) |
| `test_maintenance.py` | 44 tests automatiques |

## Installer
```
pip install -r requirements.txt
```
`mcp` doit rester en version 1.x (`mcp>=1.9,<2`). La version 2 a retiré `mcp.server.fastmcp`.

## Secret obligatoire
Le secret signe les jetons. Il ne doit JAMAIS être dans Git.

PowerShell :
```
$env:MAINTIDOC_APPROVAL_SECRET = "mets-ici-une-phrase-longue-et-secrete"
```
Minimum 16 caractères. Sans secret, le programme refuse de démarrer.

## Lancer les tests
```
pytest -q
```
Résultat attendu : `44 passed`.

## Lancer la démo
Sans réseau :
```
python demo_bout_en_bout.py
```
Avec le serveur MCP (2 terminaux) :
```
# Terminal 1
python mcp_maintenance_server.py
# Terminal 2
python demo_bout_en_bout.py --mcp
```
Équipements de démo : `EQ-1001`, `EQ-1002` (utilisateur `tech_amine`).

## Dans l'interface Streamlit
Une fois :
```
python partie3_tickets_mcp\brancher_etape3.py
```
Puis, avec le secret défini dans le même terminal :
```
streamlit run app.py
```
Choisis le mode **Créer un ticket (approbation humaine)**.

## Sécurité : ce qui est vérifié
- **Droits côté serveur** : chaque outil vérifie l'utilisateur et l'équipement.
- **Pas d'énumération** : « équipement inconnu » et « accès refusé » donnent le même message.
- **Jeton HMAC-SHA256** lié à : utilisateur + équipement + contenu exact (titre et description).
- **Expiration** : 10 minutes.
- **Idempotence** : même jeton rejoué = même ticket. Même contenu déjà ouvert = pas de doublon.
- **Aucun outil MCP ne délivre de jeton.** Le modèle ne peut pas s'auto-approuver.
- **Clés API hachées** (SHA-256) dans la base.
- **Journal minimal** : pas de clé, pas de jeton, pas de description.
- **Entrées validées** : titre ≤ 120, description ≤ 2000, pas de caractères de contrôle.
- **Injection de prompt** : le texte de la demande est une donnée. Il ne peut pas sauter l'approbation (test dédié).

## Limites (honnêtes)
- Les données (équipements, historique) sont **fictives**, pour la démo.
- Les clés `demo-key-...` sont **pour la démo seulement**.
- Le rédacteur LLM (`redacteur_llm`, Ollama) existe mais n'est **pas testé** ici. Le rédacteur simple est testé.
- L'approbation humaine est en ligne de commande. Le bot Telegram (`/approve`, `/cancel`) est l'Étape 4.
- Le jeton est délivré par le même processus que l'application. En production, il faudrait un service séparé.

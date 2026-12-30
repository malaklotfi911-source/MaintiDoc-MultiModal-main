# 🔧 MaintiDoc

Assistant documentaire destiné aux techniciens de maintenance. Il exploite des manuels techniques (texte, tableaux, schémas, photos) pour répondre à des questions avec des **références vérifiables** (fichier + page).

> **État du projet : étapes 1 à 3 réalisées sur 4** — RAG multimodal, orchestration agentique (SAV) avec MCP, et fine-tuning LoRA avec deux modèles intégrés à l'application : classification de tickets (Activité 6) et extraction de factures (Activité 7). Reste l'étape 4 (clients Telegram/Discord, sécurité, déploiement).
> MaintiDoc ne pilote aucun équipement et ne remplace pas un technicien habilité.

![Interface MaintiDoc avec les 5 modes](assets/interface_5_modes.png)

## Fonctionnalités

- **Extraction multimodale** d'un PDF : texte, tableaux, images et figures vectorielles (PyMuPDF)
- **Indexation vectorielle** avec LlamaIndex, embeddings open source (`BAAI/bge-m3`) et stockage dans **PostgreSQL + pgvector**
- **Recherche d'images** avec **CLIP** et par **légendes textuelles** générées par un modèle de vision
- **Pipeline RAG** avec un LLM open source (Qwen via **Ollama**), réponses fondées sur le contexte retrouvé et citées `[fichier p.N]`
- **Agent LangChain** qui choisit ses outils de recherche (texte, tableaux, figures, recherche visuelle)
- **SAV agentique (orchestrateur LangGraph + MCP)** : un orchestrateur route la question vers l'agent dépanneur (RAG multimodal exposé par un serveur MCP) et/ou l'agent vérificateur de garantie — voir [partie2_sav_agentique](partie2_sav_agentique/README.md)
- **Classification de tickets avec un modèle fine-tuné (Activité 6)** : Qwen2.5-1.5B-Instruct adapté par LoRA (dossier `adaptateur/`, entraînement dans le dépôt [Fine-Tuning-LLM-Qwen-LoRA](https://github.com/malaklotfi911-source/Fine-Tuning-LLM-Qwen-LoRA)) qui renvoie la catégorie, la priorité et le caractère bloquant d'un ticket en JSON
- **Extraction de factures avec un modèle multimodal fine-tuné (Activité 7)** : Qwen2.5-VL-3B-Instruct adapté par LoRA (dossier `resultats/adaptateur/`, entraînement dans le dépôt [Fine-Tuning-Multimodal-Qwen2.5-VL-Factures](https://github.com/malaklotfi911-source/Fine-Tuning-Multimodal-Qwen2.5-VL-Factures)) qui lit l'image d'une facture et renvoie ses données en JSON
- **Interface Streamlit** : chargement du PDF, chat, choix du pipeline (Agent LangChain, RAG simple, SAV agentique, classification de ticket, extraction de facture), photo optionnelle, affichage des sources consultées

## Architecture

```mermaid
flowchart LR
    PDF[PDF] --> P[Extraction PyMuPDF]
    P --> T[Texte + tableaux]
    P --> I[Images / figures]
    I --> V[Modèle de vision<br/>légendes]
    I --> C[CLIP]
    T --> E[Embeddings bge-m3]
    V --> E
    E --> PG[(PostgreSQL<br/>pgvector)]
    C --> PG
    Q[Question] --> A[Agent LangChain<br/>Qwen / Ollama]
    A -->|outils| PG
    PG --> A
    A --> R[Réponse + sources]
```

## Prérequis

- Python 3.10+ (testé avec 3.12)
- [Docker](https://www.docker.com/) (pour PostgreSQL + pgvector)
- [Ollama](https://ollama.com/)
- RAM conseillée : 16 Go pour les modèles 7B ; 8 Go suffisent avec les modèles 3B
- Pour une extraction de facture rapide : un GPU (voir la section sur le mode 5)

## Installation

```bash
git clone https://github.com/<votre-compte>/maintidoc.git
cd maintidoc

# 1. Base de données
docker compose up -d

# 2. Modèles Ollama
ollama pull qwen2.5:7b        # LLM (ou qwen2.5:3b si peu de RAM)
ollama pull qwen2.5vl:3b      # légendes d'images et description de photos

# 3. Dépendances Python
python -m venv .venv
.venv\Scripts\activate        # Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
```

## Utilisation

```bash
streamlit run app.py
```

Le mode **SAV agentique (orchestrateur)** nécessite en plus le serveur MCP, lancé dans un autre terminal :

```bash
cd partie2_sav_agentique
python rag_server.py
```

Le mode **Classer un ticket (modèle fine-tuné)** ne nécessite ni Docker ni Ollama. Au premier lancement, le modèle de base Qwen2.5-1.5B-Instruct (environ 3 Go) est téléchargé depuis Hugging Face, puis gardé en cache ; l'adaptateur LoRA est lu dans le dossier `adaptateur/`.

Le mode **Extraire une facture (modèle multimodal fine-tuné)** ne nécessite ni Docker ni Ollama. Au premier lancement réel d'une extraction, le modèle de base Qwen2.5-VL-3B-Instruct (environ 7,5 Go) est téléchargé depuis Hugging Face ; l'adaptateur LoRA est lu dans le dossier `resultats/adaptateur/`. Chargez l'image d'une facture, puis cliquez sur **Extraire les données**.

1. Chargez un PDF dans la barre latérale, puis cliquez sur **Indexer le document**.
2. Posez vos questions dans le chat.
3. (Optionnel) Joignez une photo d'équipement : elle est décrite automatiquement et la description est ajoutée à la question.
4. Ouvrez **Sources consultées** pour vérifier les passages et figures utilisés.

Exemples de questions :
- « Quelles sont les valeurs de la table de comparaison des modèles ? »
- « Montre le schéma de l'architecture. »
- « Explique le mécanisme décrit à la section 3. »

Exemple en mode classification : « Renouveler le contrat d'assurance qui expire demain » renvoie `{"categorie": "administratif", "priorite": ..., "bloquant": ...}`.

Exemple en mode facture : l'image `facture_00268.jpg` renvoie un JSON avec le numéro `FAC-2026-00268`, le fournisseur, le client, les lignes et les totaux (HT 21726,8 ; TVA 4345,36 ; TTC 26072,16).

## Structure du projet

| Fichier | Rôle |
|---|---|
| `app.py` | Interface Streamlit (5 modes) |
| `agent.py` | Agent LangChain et prompt système |
| `tools.py` | Outils de recherche (texte, tableaux, figures, CLIP) |
| `ingest.py` | Extraction du PDF, légendes, indexation |
| `stores.py` | Connexions pgvector, modèles d'embeddings et CLIP |
| `config.py` | Paramètres (modèles, base de données) |
| `classifier.py` | Chargement de Qwen2.5-1.5B + adaptateur LoRA et classification de tickets |
| `adaptateur/` | Adaptateur LoRA de l'Activité 6 (classification de tickets) |
| `factures_extractor.py` | Chargement de Qwen2.5-VL-3B + adaptateur LoRA et extraction de factures |
| `resultats/` | Activité 7 : adaptateur LoRA, courbes d'entraînement, comparaison avant/après, prédictions de test |
| `partie2_sav_agentique/` | SAV agentique : orchestrateur LangGraph, agents, serveur MCP |
| `docker-compose.yml` | PostgreSQL + pgvector |

## Configuration

Les modèles se règlent dans `config.py` ou par variables d'environnement :

| Variable | Défaut | Description |
|---|---|---|
| `LLM_MODEL` | `qwen2.5:7b` | LLM de génération (doit gérer les appels d'outils) |
| `VLM_MODEL` | `qwen2.5vl:3b` | Modèle de vision |
| `PGHOST`, `PGPORT` | `localhost`, `5432` | Connexion PostgreSQL |

Pour changer le modèle d'embeddings, modifiez aussi `EMBED_DIM` (1024 pour `bge-m3`) et recréez les tables.

## Réinitialiser l'index

```bash
docker compose exec db psql -U maintidoc -d maintidoc -c "DROP TABLE IF EXISTS data_text_chunks, data_clip_images;"
```

## Dépannage

| Erreur | Cause et solution |
|---|---|
| `model '...' not found (404)` | Modèle non téléchargé : `ollama pull <modèle>` |
| `unable to allocate ... buffer (500)` | RAM insuffisante : utiliser un modèle plus petit (3B), fermer d'autres applications |
| Résultats en double | Document indexé plusieurs fois : réinitialiser l'index (voir ci-dessus) |
| Schéma introuvable | Les figures vectorielles sont détectées par heuristique ; vérifier le dossier `data/images` |
| Mode classification : erreur au chargement | Vérifier que le dossier `adaptateur/` est à côté de `app.py` et que `peft` est installé |
| Mode facture : erreur au chargement | Vérifier que le dossier `resultats/adaptateur/` est à côté de `app.py` et que `peft` et `torchvision` sont installés (`pip install -r requirements.txt`) |
| Mode facture : extraction très longue | Normal sur un PC sans GPU (plus de 20 minutes). Utiliser une image de test pré-calculée ou un GPU |

## Limites connues

- L'extraction de tableaux fonctionne mieux sur les tableaux à bordures.
- CLIP comprend surtout l'anglais pour les requêtes textuelles.
- La qualité des légendes dépend du modèle de vision choisi.
- Les réponses doivent toujours être vérifiées dans les sources citées.
- Le modèle de classification est petit et entraîné sur peu d'exemples (24) : le format JSON et la catégorie sont fiables, la priorité et le caractère bloquant le sont moins.
- Le modèle d'extraction de factures a été entraîné sur des factures qui se ressemblent beaucoup ; il peut se tromper sur des factures très différentes ou sur un nombre mal lu (exemple observé : 1138,5 lu 138,5).
- Sans GPU, l'extraction d'une facture est très lente ; l'application affiche des résultats pré-calculés pour 10 factures de test.

## Feuille de route

- [x] **Étape 1** — RAG multimodal
- [x] **Étape 2** — Orchestration agentique et MCP (SAV : orchestrateur LangGraph, agents dépanneur et vérificateur de garantie, serveur MCP) → voir [partie2_sav_agentique](partie2_sav_agentique/README.md)
- [x] **Étape 3** — Fine-tuning LoRA, intégré dans l'application : classification de tickets (Qwen2.5-1.5B, dépôt [Fine-Tuning-LLM-Qwen-LoRA](https://github.com/malaklotfi911-source/Fine-Tuning-LLM-Qwen-LoRA)) et extraction de factures (Qwen2.5-VL-3B, dépôt [Fine-Tuning-Multimodal-Qwen2.5-VL-Factures](https://github.com/malaklotfi911-source/Fine-Tuning-Multimodal-Qwen2.5-VL-Factures))
- [ ] **Étape 4** — Client Telegram/Discord, sécurité et déploiement

## 5ème mode : extraction de factures (Activité 7, modèle multimodal fine-tuné)

Le mode « Extraire une facture » utilise **Qwen2.5-VL-3B-Instruct** fine-tuné avec **LoRA** (couches `q_proj` et `v_proj`, r=8, alpha=16, 2 époques) pour lire l'image d'une facture et renvoyer ses données en **JSON** (numéro, dates, fournisseur, client, lignes, totaux HT/TVA/TTC).

L'entraînement a été fait sur GPU (Google Colab, T4). L'adaptateur LoRA est dans `resultats/adaptateur/`, le code d'inférence dans `factures_extractor.py`. Le notebook complet, le compte rendu et l'analyse des erreurs sont dans le dépôt [Fine-Tuning-Multimodal-Qwen2.5-VL-Factures](https://github.com/malaklotfi911-source/Fine-Tuning-Multimodal-Qwen2.5-VL-Factures).

### Résultats sur 30 factures de test

| Métrique | Avant fine-tuning | Après fine-tuning | Gain (points) |
|---|---|---|---|
| JSON strict | 100,0 % | 100,0 % | 0,0 |
| Numéro exact | 100,0 % | 100,0 % | 0,0 |
| TTC exact | 100,0 % | 100,0 % | 0,0 |
| Champs exacts | 98,5 % | 99,8 % | +1,3 |
| Lignes exactes | 73,3 % | 93,3 % | +20,0 |
| Facture exacte | 63,3 % | 93,3 % | +30,0 |

Les courbes d'entraînement sont dans `resultats/historique.png` et la comparaison dans `resultats/comparaison.png`.

### Note sur la démonstration (GPU / CPU)

Sur GPU (Colab), l'extraction d'une facture prend environ 17 à 30 secondes. Sur un PC sans GPU, le modèle de 3 milliards de paramètres met plus de 20 minutes par facture. Pour la démonstration, l'application affiche donc **instantanément** les résultats déjà calculés sur GPU pour 10 factures de test (`resultats/predictions_test.json`), avec une mention explicite. Pour toute autre image, elle lance l'extraction réelle, mais lentement sur CPU.

## Auteure

LOTFI Malak — EMSI, module IA Générative Multi-Modale (Pr Youssfi).
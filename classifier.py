import json
import pathlib
import re

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTATEUR = pathlib.Path(__file__).parent / "adaptateur"

SYSTEME = (
    "Tu es un assistant de gestion de tâches. Classe la tâche de l'utilisateur "
    "et réponds uniquement avec un objet JSON valide, sans texte autour. "
    "Champs : categorie (developpement, bug, reunion, redaction, analyse_donnees, "
    "administratif, support_client, autre), priorite (haute, moyenne, basse), "
    "bloquant (true ou false)."
)


def charger():
    """Charge le modèle de base Qwen puis applique l'adaptateur LoRA fine-tuné."""
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    modele = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    modele = PeftModel.from_pretrained(modele, str(ADAPTATEUR))
    modele.eval()
    return modele, tokenizer


def classer(modele, tokenizer, tache):
    """Retourne (texte brut généré, dict JSON ou None si le JSON est invalide)."""
    messages = [
        {"role": "system", "content": SYSTEME},
        {"role": "user", "content": tache},
    ]
    texte = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    entree = tokenizer(texte, return_tensors="pt")
    with torch.no_grad():
        sortie = modele.generate(
            **entree, max_new_tokens=64, do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    brut = tokenizer.decode(
        sortie[0][entree["input_ids"].shape[1]:], skip_special_tokens=True
    ).strip()
    try:
        trouve = re.search(r"\{.*\}", brut, re.DOTALL)
        return brut, json.loads(trouve.group(0)) if trouve else None
    except json.JSONDecodeError:
        return brut, None
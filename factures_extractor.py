import json
import pathlib
import re

import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

BASE = "Qwen/Qwen2.5-VL-3B-Instruct"
ADAPTATEUR = pathlib.Path(__file__).parent / "resultats" / "adaptateur"
MAX_TOKENS = 2024

SYSTEM_PROMPT = """
Tu es un assistant spécialisé dans l'extraction de données
structurées à partir d'images de factures.

Règles obligatoires :
- Retourne uniquement un objet JSON valide.
- Ne génère jamais de balises Markdown.
- N'ajoute aucune explication ni commentaire.
- Utilise le format AAAA-MM-JJ pour les dates.
- Utilise des nombres JSON pour les montants et les quantités.
- Utilise le point comme séparateur décimal.
- N'utilise aucun séparateur de milliers.
- Respecte les accents et la casse.
- Ne génère aucune information inexistante dans la facture.

L'objet JSON doit contenir les clés suivantes dans cet ordre :
numero, date, date_echeance, mode_paiement, devise,
fournisseur, client, lignes(lignes(designation,quantite,prix_unitaire_ht,montant_ht)), total_ht, taux_tva,
montant_tva, total_ttc.

Les objets fournisseur et client contiennent :
nom, adresse, ville.

Chaque élément de lignes contient :
designation, quantite, prix_unitaire_ht, montant_ht.

Respecte l'ordre des articles de la facture.

"""
USER_PROMPT = "Extrais les données de cette facture."

QUESTION = [
    {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": USER_PROMPT}]},
]


def charger():
    """Charge Qwen2.5-VL-3B puis applique l'adaptateur LoRA entraîné sur les factures."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.bfloat16
    processor = AutoProcessor.from_pretrained(BASE)
    processor.image_processor.size["longest_edge"] = 768 * 28 * 28
    modele = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        BASE, dtype=dtype, attn_implementation="eager"
    )
    modele = PeftModel.from_pretrained(modele, str(ADAPTATEUR)).to(device).eval()
    return modele, processor, device


@torch.inference_mode()
def extraire(modele, processor, device, image):
    """Retourne (texte brut, dict JSON ou None) pour une image de facture (chemin ou fichier)."""
    prompt = processor.apply_chat_template(QUESTION, tokenize=False, add_generation_prompt=True)
    with Image.open(image) as im:
        batch = processor(text=[prompt], images=[im.convert("RGB")], return_tensors="pt").to(device)
    ids = modele.generate(**batch, max_new_tokens=MAX_TOKENS, do_sample=False, use_cache=True)
    brut = processor.decode(ids[0, batch["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    try:
        trouve = re.search(r"\{.*\}", brut, re.DOTALL)
        return brut, json.loads(trouve.group(0)) if trouve else None
    except json.JSONDecodeError:
        return brut, None
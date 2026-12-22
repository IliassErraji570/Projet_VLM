"""Vérifie qu'un PC peut lancer le projet.  Lancer :  python src/check_machine.py"""
import sys

from net import ROOT


def main():
    ok = True
    try:
        import torch
    except OSError as e:
        print("[ERREUR] Windows bloque PyTorch :", e)
        if getattr(e, "winerror", None) == 4551:
            print("Cause : Smart App Control. Voir la section « Problèmes » de GUIDE_PRESENTATION.md.")
        return 1
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_properties(0)
        print(f"[OK] Carte NVIDIA : {gpu.name}, {gpu.total_memory / 1e9:.1f} Go")
        if gpu.total_memory < 3.5e9:
            print("[ATTENTION] Peu de mémoire GPU : préférez SmolVLM ou la version 4 bits.")
    else:
        print("[ATTENTION] PyTorch ne voit pas de carte NVIDIA : mettez à jour le pilote.")
        print("            La démo marche quand même sur le processeur, plus lentement et en précision normale.")
    for key in ("qwen", "smolvlm"):
        found = any((ROOT / "models" / key).glob("*.safetensors"))
        print(f"[{'OK' if found else 'ERREUR'}] Modèle {key}{'' if found else ' absent : python src/download_models.py ' + key}")
        ok &= found
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

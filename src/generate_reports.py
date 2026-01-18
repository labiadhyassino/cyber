import os
import subprocess
import sys

def run_script(script_name):
    """Lancement du script Python"""
    try:
        result = subprocess.run([sys.executable, script_name], 
                              capture_output=True, text=True, cwd=os.path.dirname(__file__))
        if result.returncode == 0:
            print(f"[PASS] {script_name} exécuté avec succès")
            return True
        else:
            print(f"[FAIL] Erreur dans {script_name}: {result.stderr}")
            return False
    except Exception as e:
        print(f"[FAIL] Impossible de lancer {script_name}: {e}")
        return False

def main():
    """Génération de tous les rapports"""
    scripts_to_run = [
        "train_model.py",
        "improved_neural_network.py",
        "final_comparison.py"
    ]
    
    print("Lancement de la génération des rapports...")
    
    for script in scripts_to_run:
        if not run_script(script):
            print(f"Interruption due à une erreur dans {script}")
            return
    
    print("Tous les rapports ont été générés avec succès !")
    print("Vérifiez les dossiers models/, reports/ et images/")


if __name__ == "__main__":
    main()
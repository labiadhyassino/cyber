import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from improved_neural_network import compare_models_improved, create_comprehensive_report, load_data

def main():
    """Lancement de la comparaison finale des modèles"""
    print("Lancement de la comparaison finale des modèles...")
    
    # Chargement des données
    X_train, X_test, y_train, y_test = load_data()
    
    if X_train is None:
        print("Impossible de charger les données.")
        return
    
    # Comparaison des modèles améliorés
    results = compare_models_improved(X_train, y_train, X_test, y_test)
    
    # Création du rapport
    report, fig = create_comprehensive_report(results, y_test)
    print(report)
    
    print("Comparaison finale terminée ! Les résultats sont enregistrés dans les dossiers reports/ et images/")


if __name__ == "__main__":
    main()
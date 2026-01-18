import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os

def preprocess_data():
    # Chemin vers le fichier avec les attaques
    data_dir = "D:/Datasets/CICIDS2017/MachineLearningCVE"
    file_name = "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv"
    file_path = os.path.join(data_dir, file_name)
    
    # Chargement des données
    print(f"Chargement des données depuis {file_path}")
    
    # Lecture complète du fichier
    df = pd.read_csv(file_path)
    print(f"Chargé {df.shape[0]} enregistrements")
    
    # Vérification des étiquettes
    print("Distribution des étiquettes avant traitement :")
    print(df[' Label'].value_counts())
    
    # Encodage des étiquettes : BENIGN -> 0, tout le reste -> 1 (attaque)
    df['is_attack'] = df[' Label'].apply(lambda x: 0 if x == 'BENIGN' else 1)
    
    print("Distribution des étiquettes après traitement :")
    print(df['is_attack'].value_counts())
    
    # Séparation des caractéristiques et de la cible
    X = df.drop([' Label', 'is_attack'], axis=1)
    y = df['is_attack']
    
    # Remplissage des valeurs manquantes
    X = X.fillna(X.median())
    
    # Traitement des valeurs infinies - remplacement par les valeurs finies max/min
    for col in X.select_dtypes(include=[np.number]).columns:
        # Remplacement des infinis par NaN
        X[col] = X[col].replace([np.inf, -np.inf], np.nan)
        # Remplissage des NaN par les valeurs médianes
        X[col] = X[col].fillna(X[col].median())
    
    # Normalisation des caractéristiques
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Division en ensembles d'entraînement et de test
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
    
    # Sauvegarde des données traitées
    output_dir = "D:/Datasets/CICIDS2017/Processed"
    os.makedirs(output_dir, exist_ok=True)
    
    # Sauvegarde du scaler
    joblib.dump(scaler, os.path.join(output_dir, 'scaler.pkl'))
    
    # Sauvegarde des données
    np.save(os.path.join(output_dir, 'X_train.npy'), X_train)
    np.save(os.path.join(output_dir, 'X_test.npy'), X_test)
    np.save(os.path.join(output_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(output_dir, 'y_test.npy'), y_test)
    
    print(f"Données traitées sauvegardées dans {output_dir}")
    print(f"Taille de l'ensemble d'entraînement : {X_train.shape}")
    print(f"Taille de l'ensemble de test : {X_test.shape}")
    
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    preprocess_data()
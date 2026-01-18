#!/usr/bin/env python3
"""
AI CyberGuard - Module d'entraînement des modèles
Version corrigée sans erreurs
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import joblib
import json
from datetime import datetime

# Apprentissage automatique
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, confusion_matrix, classification_report)
from sklearn.datasets import make_classification
from sklearn.utils.class_weight import compute_class_weight

# Import TensorFlow
TENSORFLOW_AVAILABLE = False
try:
    import tensorflow as tf
    tf.get_logger().setLevel('ERROR')
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, BatchNormalization, Dropout
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.metrics import Precision, Recall, AUC
    TENSORFLOW_AVAILABLE = True
    print(f"[OK] TensorFlow {tf.__version__} chargé avec succès")
except Exception as e:
    print(f"[WARNING] TensorFlow non disponible: {e}")
    TENSORFLOW_AVAILABLE = False

# Création des répertoires
def create_directories():
    """Création des répertoires nécessaires"""
    directories = ['models', 'images', 'reports', 'data']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"[OK] Répertoire {directory} créé")

def create_sample_data(n_samples=10000):
    """Création de données synthétiques pour la démonstration"""
    print("Création de données synthétiques...")
    
    # Créer des données réalistes de trafic réseau
    np.random.seed(42)
    
    # Classification de base: trafic normal vs attaques
    X, y = make_classification(
        n_samples=n_samples,
        n_features=30,
        n_informative=20,
        n_redundant=10,
        n_classes=2,
        weights=[0.85, 0.15],  # 85% normal, 15% attaques
        random_state=42
    )
    
    # Créer un DataFrame avec des noms de caractéristiques réalistes
    feature_names = [
        'duration', 'protocol_type', 'service', 'flag', 'src_bytes',
        'dst_bytes', 'land', 'wrong_fragment', 'urgent', 'hot',
        'num_failed_logins', 'logged_in', 'num_compromised', 'root_shell',
        'su_attempted', 'num_root', 'num_file_creations', 'num_shells',
        'num_access_files', 'num_outbound_cmds', 'is_host_login',
        'is_guest_login', 'count', 'srv_count', 'serror_rate',
        'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate', 'same_srv_rate',
        'diff_srv_rate'
    ]
    
    # Créer le DataFrame
    df = pd.DataFrame(X, columns=feature_names)
    
    # Ajouter la variable cible
    attack_types = ['normal', 'dos', 'probe', 'r2l', 'u2r']
    # Créer les types d'attaques
    attack_types = []
    for label in y:
        if label == 0:
            attack_types.append('normal')
        else:
            attack_types.append(np.random.choice(['dos', 'probe', 'r2l', 'u2r']))
    df['attack_type'] = attack_types
    df['is_attack'] = y
    
    print(f"Créé {n_samples} échantillons de données")
    print(f"Trafic normal: {sum(y == 0)} ({sum(y == 0)/n_samples*100:.1f}%)")
    print(f"Attaques: {sum(y == 1)} ({sum(y == 1)/n_samples*100:.1f}%)")
    
    return df

def preprocess_data(data):
    """Prétraitement des données"""
    print("Prétraitement des données...")
    
    # Sélectionner les caractéristiques numériques
    numeric_features = data.select_dtypes(include=[np.number]).columns.tolist()
    
    # Exclure les variables cibles
    if 'is_attack' in numeric_features:
        numeric_features.remove('is_attack')
    
    # Remplir les valeurs manquantes
    X = data[numeric_features].fillna(0)
    y = data['is_attack'].values
    
    print(f"Dimensions des données: {X.shape}")
    print(f"Nombre de caractéristiques: {len(numeric_features)}")
    
    return X, y, numeric_features

class ImprovedRandomForest:
    """Modèle Random Forest amélioré"""
    
    def __init__(self):
        self.model = None
        self.scaler = None
        self.feature_names = None
        
    def train(self, X_train, y_train, X_val=None, y_val=None):
        """Entraînement du modèle"""
        print("Entraînement du Random Forest...")
        
        # Normalisation des données
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Création du modèle avec paramètres optimaux
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            bootstrap=True,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'
        )
        
        # Entraînement
        start_time = time.time()
        self.model.fit(X_train_scaled, y_train)
        training_time = time.time() - start_time
        
        print(f"Entraînement terminé en {training_time:.2f} secondes")
        
        return training_time
    
    def evaluate(self, X_test, y_test):
        """Évaluation du modèle"""
        if self.model is None or self.scaler is None:
            raise ValueError("Le modèle n'est pas entraîné!")
        
        X_test_scaled = self.scaler.transform(X_test)
        y_pred = self.model.predict(X_test_scaled)
        y_pred_proba = self.model.predict_proba(X_test_scaled)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'classification_report': classification_report(y_test, y_pred, zero_division=0)
        }
        
        return metrics, y_pred, y_pred_proba

class ImprovedNeuralNetwork:
    """Réseau de neurones amélioré"""
    
    def __init__(self, input_shape):
        self.input_shape = input_shape
        self.model = None
        self.scaler = None
        self.history = None
        
        if TENSORFLOW_AVAILABLE:
            self._build_model()
        else:
            raise ImportError("TensorFlow n'est pas disponible")
    
    def _build_model(self):
        """Création de l'architecture du réseau de neurones"""
        self.model = Sequential([
            Dense(128, activation='relu', input_shape=(self.input_shape,)),
            BatchNormalization(),
            Dropout(0.3),
            
            Dense(64, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            
            Dense(32, activation='relu'),
            BatchNormalization(),
            Dropout(0.2),
            
            Dense(16, activation='relu'),
            Dropout(0.1),
            
            Dense(1, activation='sigmoid')
        ])
        
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy', Precision(name='precision'), Recall(name='recall')]
        )
        
        print("Architecture du réseau de neurones créée")
        print(f"Paramètres: {self.model.count_params()}")
    
    def train(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=128):
        """Entraînement du réseau de neurones"""
        print("Entraînement du réseau de neurones...")
        
        # Normalisation des données
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        
        # Callbacks pour améliorer l'entraînement
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=8,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        # Entraînement
        start_time = time.time()
        self.history = self.model.fit(
            X_train_scaled, y_train,
            validation_data=(X_val_scaled, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        training_time = time.time() - start_time
        
        print(f"Entraînement terminé en {training_time:.2f} secondes")
        
        return training_time
    
    def evaluate(self, X_test, y_test):
        """Évaluation du modèle"""
        if self.model is None or self.scaler is None:
            raise ValueError("Le modèle n'est pas entraîné!")
        
        X_test_scaled = self.scaler.transform(X_test)
        y_pred_proba = self.model.predict(X_test_scaled, verbose=0).flatten()
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'classification_report': classification_report(y_test, y_pred, zero_division=0)
        }
        
        return metrics, y_pred, y_pred_proba
    
    def plot_training_history(self):
        """Visualisation du processus d'entraînement"""
        if self.history is None:
            return None
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Perte
        axes[0, 0].plot(self.history.history['loss'], label='Perte Entraînement')
        axes[0, 0].plot(self.history.history['val_loss'], label='Perte Validation')
        axes[0, 0].set_title('Perte du Modèle')
        axes[0, 0].set_ylabel('Perte')
        axes[0, 0].set_xlabel('Époque')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Précision
        axes[0, 1].plot(self.history.history['accuracy'], label='Précision Entraînement')
        axes[0, 1].plot(self.history.history['val_accuracy'], label='Précision Validation')
        axes[0, 1].set_title('Précision du Modèle')
        axes[0, 1].set_ylabel('Précision')
        axes[0, 1].set_xlabel('Époque')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Precision
        if 'precision' in self.history.history:
            axes[1, 0].plot(self.history.history['precision'], label='Precision Entraînement')
            axes[1, 0].plot(self.history.history['val_precision'], label='Precision Validation')
            axes[1, 0].set_title('Precision du Modèle')
            axes[1, 0].set_ylabel('Precision')
            axes[1, 0].set_xlabel('Époque')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # Rappel
        if 'recall' in self.history.history:
            axes[1, 1].plot(self.history.history['recall'], label='Rappel Entraînement')
            axes[1, 1].plot(self.history.history['val_recall'], label='Rappel Validation')
            axes[1, 1].set_title('Rappel du Modèle')
            axes[1, 1].set_ylabel('Rappel')
            axes[1, 1].set_xlabel('Époque')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig('images/neural_network_training.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        return fig

def compare_models(X_train, X_test, y_train, y_test):
    """Comparaison des modèles"""
    print("\nCOMPARAISON DES MODÈLES")
    print("=" * 50)
    
    results = {}
    
    # 1. Random Forest
    print("\n1. Random Forest")
    print("-" * 30)
    rf_model = ImprovedRandomForest()
    rf_time = rf_model.train(X_train, y_train)
    rf_metrics, rf_pred, rf_proba = rf_model.evaluate(X_test, y_test)
    
    results['Random Forest'] = {
        'model': rf_model,
        'metrics': rf_metrics,
        'training_time': rf_time,
        'predictions': rf_pred,
        'probabilities': rf_proba
    }
    
    print(f"Précision: {rf_metrics['accuracy']:.4f}")
    print(f"Precision: {rf_metrics['precision']:.4f}")
    print(f"Rappel: {rf_metrics['recall']:.4f}")
    print(f"Score F1: {rf_metrics['f1']:.4f}")
    
    # 2. Réseau de Neurones (si TensorFlow est disponible)
    if TENSORFLOW_AVAILABLE:
        print("\n2. Réseau de Neurones")
        print("-" * 30)
        
        try:
            # Diviser l'ensemble d'entraînement en train et validation
            X_train_nn, X_val_nn, y_train_nn, y_val_nn = train_test_split(
                X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
            )
            
            nn_model = ImprovedNeuralNetwork(X_train.shape[1])
            nn_time = nn_model.train(X_train_nn, y_train_nn, X_val_nn, y_val_nn, epochs=50)
            nn_metrics, nn_pred, nn_proba = nn_model.evaluate(X_test, y_test)
            
            results['Réseau de Neurones'] = {
                'model': nn_model,
                'metrics': nn_metrics,
                'training_time': nn_time,
                'predictions': nn_pred,
                'probabilities': nn_proba
            }
            
            print(f"Précision: {nn_metrics['accuracy']:.4f}")
            print(f"Precision: {nn_metrics['precision']:.4f}")
            print(f"Rappel: {nn_metrics['recall']:.4f}")
            print(f"Score F1: {nn_metrics['f1']:.4f}")
            
            # Visualisation de l'entraînement du réseau de neurones
            nn_model.plot_training_history()
            
        except Exception as e:
            print(f"Erreur lors de l'entraînement du réseau de neurones: {e}")
    
    return results

def create_visualizations(results, y_test):
    """Création des visualisations de comparaison"""
    print("\nCréation des visualisations...")
    
    # Comparaison des métriques
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    models = list(results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    colors = ['skyblue', 'lightgreen', 'lightcoral', 'lightyellow']
    
    for i, metric in enumerate(metrics):
        ax = axes[i//2, i%2]
        values = [results[model]['metrics'][metric] for model in models]
        
        bars = ax.bar(models, values, color=colors[:len(models)])
        ax.set_title(f'Comparaison de {metric.capitalize()}')
        ax.set_ylabel(metric.capitalize())
        ax.set_ylim(0, 1)
        
        # Ajouter les valeurs sur les barres
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{value:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('images/model_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Matrices de confusion
    fig, axes = plt.subplots(1, len(results), figsize=(6*len(results), 5))
    if len(results) == 1:
        axes = [axes]
    
    for i, (model_name, result) in enumerate(results.items()):
        cm = result['metrics']['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i])
        axes[i].set_title(f'{model_name}\nMatrice de Confusion')
        axes[i].set_xlabel('Prédit')
        axes[i].set_ylabel('Réel')
    
    plt.tight_layout()
    plt.savefig('images/confusion_matrices.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Visualisations sauvegardées dans le dossier 'images/'")

def save_models_and_results(results):
    """Sauvegarde des modèles et résultats"""
    print("\nSauvegarde des modèles et résultats...")
    
    # Sauvegarde des modèles
    for model_name, result in results.items():
        model = result['model']
        
        if model_name == 'Random Forest':
            joblib.dump(model.model, 'models/random_forest.pkl')
            joblib.dump(model.scaler, 'models/rf_scaler.pkl')
            print(f"[OK] Modèle Random Forest sauvegardé")
        
        elif model_name == 'Réseau de Neurones' and TENSORFLOW_AVAILABLE:
            model.model.save('models/neural_network.h5')
            joblib.dump(model.scaler, 'models/nn_scaler.pkl')
            print(f"[OK] Modèle Réseau de Neurones sauvegardé")
    
    # Sauvegarde des résultats en JSON
    json_results = {}
    for model_name, result in results.items():
        json_results[model_name] = {
            'accuracy': float(result['metrics']['accuracy']),
            'precision': float(result['metrics']['precision']),
            'recall': float(result['metrics']['recall']),
            'f1': float(result['metrics']['f1']),
            'training_time': float(result['training_time'])
        }
    
    with open('reports/model_comparison.json', 'w', encoding='utf-8') as f:
        json.dump(json_results, f, indent=4, ensure_ascii=False)
    
    # Création du rapport textuel
    report = "AI CYBERGUARD - RAPPORT DE COMPARAISON DES MODÈLES\n"
    report += "=" * 50 + "\n"
    report += f"Date de création: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    
    for model_name, result in results.items():
        report += f"{model_name}:\n"
        report += f"  Temps d'entraînement: {result['training_time']:.2f} sec\n"
        report += f"  Précision: {result['metrics']['accuracy']:.4f}\n"
        report += f"  Precision: {result['metrics']['precision']:.4f}\n"
        report += f"  Rappel: {result['metrics']['recall']:.4f}\n"
        report += f"  Score F1: {result['metrics']['f1']:.4f}\n\n"
        report += "  Rapport de classification:\n"
        report += result['metrics']['classification_report'] + "\n\n"
    
    with open('reports/detailed_report.txt', 'w', encoding='utf-8') as f:
        f.write(report)
    
    print("[OK] Résultats sauvegardés dans le dossier 'reports/'")

def main():
    """Fonction principale"""
    print("AI CYBERGUARD - SYSTÈME D'ENTRAÎNEMENT DES MODÈLES")
    print("=" * 60)
    
    # Création des répertoires
    create_directories()
    
    try:
        # Création des données
        print("\n1. CRÉATION DES DONNÉES")
        print("-" * 30)
        data = create_sample_data(15000)
        
        # Prétraitement
        print("\n2. PRÉTRAITEMENT DES DONNÉES")
        print("-" * 30)
        X, y, feature_names = preprocess_data(data)
        
        # Division en train/test
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Taille de l'ensemble d'entraînement: {X_train.shape}")
        print(f"Taille de l'ensemble de test: {X_test.shape}")
        
        # Comparaison des modèles
        print("\n3. ENTRAÎNEMENT ET COMPARAISON DES MODÈLES")
        print("-" * 30)
        results = compare_models(X_train, X_test, y_train, y_test)
        
        # Visualisation
        print("\n4. CRÉATION DES VISUALISATIONS")
        print("-" * 30)
        create_visualizations(results, y_test)
        
        # Sauvegarde
        print("\n5. SAUVEGARDE DES RÉSULTATS")
        print("-" * 30)
        save_models_and_results(results)
        
        print("\n" + "=" * 60)
        print("ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS!")
        print("=" * 60)
        print("Résultats:")
        print("📁 models/ - Modèles entraînés")
        print("📁 images/ - Graphiques et visualisations") 
        print("📁 reports/ - Rapports et métriques")
        
        if TENSORFLOW_AVAILABLE:
            print("\n[OK] TensorFlow: Entièrement fonctionnel")
        else:
            print("\n[WARNING] TensorFlow: Non disponible (seul Random Forest utilisé)")
            
    except Exception as e:
        print(f"\nErreur critique: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os
import time
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Configuration de la page
st.set_page_config(
    page_title="AI CyberGuard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Import scikit-learn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.datasets import make_classification

# Import TensorFlow avec gestion des erreurs
TENSORFLOW_AVAILABLE = False
try:
    import tensorflow as tf
    tf.get_logger().setLevel('ERROR')
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping
    TENSORFLOW_AVAILABLE = True
    print(f"✓ TensorFlow {tf.__version__} chargé")
except Exception as e:
    print(f"⚠️ TensorFlow non disponible: {e}")
    TENSORFLOW_AVAILABLE = False

# Création des répertoires
def create_directories():
    """Création des répertoires nécessaires"""
    directories = ['models', 'data', 'reports', 'images']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)

create_directories()

# Classe pour la gestion des modèles
class CyberGuardModel:
    def __init__(self):
        self.rf_model = None
        self.nn_model = None
        self.scaler = None
        self.label_encoder = None
        self.feature_names = None
        self.is_trained = False
        
    def create_sample_data(self, n_samples=10000):
        """Création de données synthétiques pour l'entraînement"""
        st.info("Création de données synthétiques pour la démonstration...")
        
        # Créer des données similaires au trafic réseau
        np.random.seed(42)
        
        # Caractéristiques de base
        X, y_binary = make_classification(
            n_samples=n_samples,
            n_features=20,
            n_informative=15,
            n_redundant=5,
            n_classes=2,
            weights=[0.8, 0.2],  # 80% trafic normal, 20% attaques
            random_state=42
        )
        
        # Créer des caractéristiques plus réalistes
        data = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(20)])
        
        # Ajouter des caractéristiques spécifiques à la cybersécurité
        data['packet_size'] = np.random.normal(500, 200, n_samples)
        data['duration'] = np.random.exponential(2, n_samples)
        data['src_port'] = np.random.randint(1024, 65536, n_samples)
        data['dst_port'] = np.random.choice([80, 443, 22, 23, 53, 25], n_samples)
        data['protocol'] = np.random.choice(['TCP', 'UDP', 'ICMP'], n_samples)
        
        # Créer des types d'attaques
        attack_types = ['Normal', 'DoS', 'Probe', 'R2L', 'U2R']
        attack_count = sum(y_binary)
        if attack_count > 0:
            y_multi = np.zeros_like(y_binary)
            attack_indices = np.where(y_binary == 1)[0]
            y_multi[attack_indices] = np.random.choice([1, 2, 3, 4], attack_count)
        else:
            y_multi = np.zeros_like(y_binary)
        data['is_attack'] = y_binary
        
        return data
    
    def preprocess_data(self, data):
        """Prétraitement des données"""
        # Encoder les variables catégorielles
        if 'protocol' in data.columns:
            le_protocol = LabelEncoder()
            data['protocol_encoded'] = le_protocol.fit_transform(data['protocol'])
        
        # Sélectionner les caractéristiques numériques
        numeric_features = data.select_dtypes(include=[np.number]).columns.tolist()
        if 'is_attack' in numeric_features:
            numeric_features.remove('is_attack')
        
        X = data[numeric_features].fillna(0)
        y = data['is_attack'] if 'is_attack' in data.columns else np.zeros(len(data))
        
        # Sauvegarder les noms de features lors du premier appel (entraînement)
        if self.feature_names is None:
            self.feature_names = numeric_features
        
        return X, y
    
    def train_models(self, data):
        """Entraînement des modèles"""
        X, y = self.preprocess_data(data)
        
        # Division des données
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Normalisation
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        results = {}
        
        # 1. Random Forest
        st.info("Entraînement du modèle Random Forest...")
        self.rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            class_weight='balanced'
        )
        
        start_time = time.time()
        self.rf_model.fit(X_train_scaled, y_train)
        rf_time = time.time() - start_time
        
        rf_pred = self.rf_model.predict(X_test_scaled)
        rf_accuracy = accuracy_score(y_test, rf_pred)
        
        results['Random Forest'] = {
            'accuracy': rf_accuracy,
            'time': rf_time,
            'predictions': rf_pred,
            'y_test': y_test
        }
        
        # 2. Réseau de neurones (si TensorFlow est disponible)
        if TENSORFLOW_AVAILABLE:
            st.info("Entraînement du réseau de neurones...")
            try:
                self.nn_model = Sequential([
                    Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],)),
                    BatchNormalization(),
                    Dropout(0.3),
                    Dense(32, activation='relu'),
                    BatchNormalization(),
                    Dropout(0.3),
                    Dense(16, activation='relu'),
                    Dropout(0.2),
                    Dense(1, activation='sigmoid')
                ])
                
                self.nn_model.compile(
                    optimizer=Adam(learning_rate=0.001),
                    loss='binary_crossentropy',
                    metrics=['accuracy']
                )
                
                start_time = time.time()
                self.nn_model.fit(
                    X_train_scaled, y_train,
                    epochs=50,
                    batch_size=32,
                    validation_split=0.2,
                    verbose=0,
                    callbacks=[EarlyStopping(patience=5, restore_best_weights=True)]
                )
                nn_time = time.time() - start_time
                
                nn_pred_proba = self.nn_model.predict(X_test_scaled, verbose=0)
                nn_pred = (nn_pred_proba > 0.5).astype(int).flatten()
                nn_accuracy = accuracy_score(y_test, nn_pred)
                
                results['Réseau de Neurones'] = {
                    'accuracy': nn_accuracy,
                    'time': nn_time,
                    'predictions': nn_pred,
                    'y_test': y_test
                }
            except Exception as e:
                st.error(f"Erreur lors de l'entraînement du réseau de neurones: {e}")
        
        self.is_trained = True
        self.save_models()
        
        return results
    
    def save_models(self):
        """Sauvegarde des modèles entraînés"""
        try:
            if self.rf_model is not None:
                joblib.dump(self.rf_model, 'models/random_forest.pkl')
            if self.scaler is not None:
                joblib.dump(self.scaler, 'models/scaler.pkl')
            if self.feature_names is not None:
                joblib.dump(self.feature_names, 'models/feature_names.pkl')
            if self.nn_model is not None and TENSORFLOW_AVAILABLE:
                self.nn_model.save('models/neural_network.h5')
            st.success("Modèles sauvegardés avec succès !")
        except Exception as e:
            st.error(f"Erreur lors de la sauvegarde des modèles: {e}")
    
    def load_models(self):
        """Chargement des modèles entraînés"""
        try:
            if os.path.exists('models/random_forest.pkl'):
                self.rf_model = joblib.load('models/random_forest.pkl')
            if os.path.exists('models/scaler.pkl'):
                self.scaler = joblib.load('models/scaler.pkl')
            if os.path.exists('models/feature_names.pkl'):
                self.feature_names = joblib.load('models/feature_names.pkl')
            if os.path.exists('models/neural_network.h5') and TENSORFLOW_AVAILABLE:
                self.nn_model = load_model('models/neural_network.h5')
            
            if self.rf_model is not None or self.nn_model is not None:
                self.is_trained = True
                return True
        except Exception as e:
            st.error(f"Erreur lors du chargement des modèles: {e}")
        return False
    
    def predict(self, data):
        """Prédiction pour de nouvelles données"""
        if not self.is_trained:
            return None
        
        X, _ = self.preprocess_data(data)
        
        # Aligner les colonnes avec celles de l'entraînement
        if self.feature_names is not None:
            # Ajouter les colonnes manquantes avec des zéros
            for col in self.feature_names:
                if col not in X.columns:
                    X[col] = 0
            
            # Supprimer les colonnes en trop et réordonner
            X = X[self.feature_names]
        
        if self.scaler is not None:
            X_scaled = self.scaler.transform(X)
        else:
            X_scaled = X
        
        predictions = {}
        
        if self.rf_model is not None:
            rf_pred = self.rf_model.predict(X_scaled)
            rf_proba = self.rf_model.predict_proba(X_scaled)[:, 1]
            predictions['Random Forest'] = {
                'predictions': rf_pred,
                'probabilities': rf_proba
            }
        
        if self.nn_model is not None and TENSORFLOW_AVAILABLE:
            nn_proba = self.nn_model.predict(X_scaled, verbose=0).flatten()
            nn_pred = (nn_proba > 0.5).astype(int)
            predictions['Réseau de Neurones'] = {
                'predictions': nn_pred,
                'probabilities': nn_proba
            }
        
        return predictions

# Initialisation du modèle
@st.cache_resource
def get_model():
    model = CyberGuardModel()
    model.load_models()
    return model

cyber_model = get_model()

# Page principale
def main_page():
    st.title("🛡️ AI CyberGuard - Système de Détection de Cyberattaques")
    
    st.markdown("""
    ### Bienvenue dans AI CyberGuard !
    
    Ceci est un système intelligent de détection de cyberattaques utilisant l'apprentissage automatique 
    pour analyser le trafic réseau et identifier les menaces potentielles.
    
    **Capacités du système :**
    - 🤖 Apprentissage automatique (Random Forest + Réseaux de neurones)
    - 📊 Analyse du trafic réseau en temps réel
    - 📈 Visualisation des menaces et statistiques
    - 🔍 Analytique détaillée des attaques
    """)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Modèles", "2", "RF + RN")
    with col2:
        st.metric("TensorFlow", "✓" if TENSORFLOW_AVAILABLE else "✗", 
                 "Disponible" if TENSORFLOW_AVAILABLE else "Non disponible")
    with col3:
        st.metric("Statut", "🟢" if cyber_model.is_trained else "🔴",
                 "Prêt" if cyber_model.is_trained else "Nécessite entraînement")

def training_page():
    st.title("🎯 Entraînement des Modèles")
    
    st.markdown("""
    Sur cette page, vous pouvez entraîner les modèles d'apprentissage automatique 
    pour la détection de cyberattaques.
    """)
    
    col1, col2 = st.columns([3, 1])
    
    with col2:
        n_samples = st.number_input("Nombre d'échantillons", 1000, 50000, 10000, 1000)
        
        if st.button("🚀 Démarrer l'entraînement", type="primary"):
            with st.spinner("Création des données et entraînement des modèles..."):
                # Création des données
                data = cyber_model.create_sample_data(n_samples)
                
                # Entraînement des modèles
                results = cyber_model.train_models(data)
                
                st.success("Entraînement terminé !")
                
                # Affichage des résultats
                st.subheader("📈 Résultats de l'entraînement")
                
                for model_name, result in results.items():
                    col_metric1, col_metric2 = st.columns(2)
                    with col_metric1:
                        st.metric(f"{model_name} - Précision", 
                                f"{result['accuracy']:.3f}",
                                f"{result['accuracy']*100:.1f}%")
                    with col_metric2:
                        st.metric(f"{model_name} - Temps", 
                                f"{result['time']:.2f} sec")
                
                # Matrice de confusion
                fig, axes = plt.subplots(1, len(results), figsize=(12, 5))
                if len(results) == 1:
                    axes = [axes]
                
                for i, (model_name, result) in enumerate(results.items()):
                    cm = confusion_matrix(result['y_test'], result['predictions'])
                    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i])
                    axes[i].set_title(f'{model_name}\nMatrice de Confusion')
                    axes[i].set_xlabel('Prédit')
                    axes[i].set_ylabel('Réel')
                
                st.pyplot(fig)
    
    with col1:
        if cyber_model.is_trained:
            st.success("✅ Modèles entraînés et prêts à l'emploi !")
            
            # Affichage des informations sur les modèles
            st.subheader("ℹ️ Informations sur les modèles")
            
            model_info = []
            if cyber_model.rf_model is not None:
                model_info.append({"Modèle": "Random Forest", "Statut": "✅ Chargé", "Type": "Ensemble"})
            if cyber_model.nn_model is not None:
                model_info.append({"Modèle": "Réseau de Neurones", "Statut": "✅ Chargé", "Type": "Deep Learning"})
            
            if model_info:
                st.dataframe(pd.DataFrame(model_info), use_container_width=True)
        else:
            st.info("⚠️ Modèles non entraînés. Cliquez sur 'Démarrer l'entraînement' pour créer les modèles.")

def detection_page():
    st.title("🔍 Détection des Attaques")
    
    if not cyber_model.is_trained:
        st.error("❌ Modèles non entraînés ! Rendez-vous sur la page 'Entraînement des modèles'.")
        return
    
    st.markdown("### Chargez des données pour analyse ou créez des données de test")
    
    tab1, tab2 = st.tabs(["📄 Charger un fichier", "🎲 Données de test"])
    
    with tab1:
        uploaded_file = st.file_uploader("Sélectionnez un fichier CSV", type=['csv'])
        
        if uploaded_file is not None:
            data = pd.read_csv(uploaded_file)
            analyze_data(data)
    
    with tab2:
        col1, col2 = st.columns([1, 3])
        
        with col1:
            test_samples = st.number_input("Nombre d'enregistrements de test", 10, 1000, 100)
            if st.button("Créer des données de test"):
                test_data = cyber_model.create_sample_data(test_samples)
                analyze_data(test_data)

def analyze_data(data):
    """Analyse des données chargées"""
    st.subheader("📊 Analyse des données")
    
    # Affichage des premières lignes
    st.write("**5 premières lignes des données :**")
    st.dataframe(data.head())
    
    # Obtenir les prédictions
    predictions = cyber_model.predict(data)
    
    if predictions:
        st.subheader("🎯 Résultats de détection")
        
        # Créer un tableau récapitulatif des résultats
        results_df = data.copy()
        
        for model_name, pred_data in predictions.items():
            results_df[f'{model_name}_prediction'] = pred_data['predictions']
            results_df[f'{model_name}_probability'] = pred_data['probabilities']
        
        # Affichage des statistiques
        col1, col2, col3 = st.columns(3)
        
        total_records = len(data)
        
        for i, (model_name, pred_data) in enumerate(predictions.items()):
            attacks_detected = sum(pred_data['predictions'])
            attack_rate = attacks_detected / total_records * 100
            
            if i == 0:
                with col1:
                    st.metric("Total d'enregistrements", total_records)
            elif i == 1:
                with col2:
                    st.metric(f"{model_name} - Attaques", attacks_detected, f"{attack_rate:.1f}%")
            else:
                with col3:
                    st.metric(f"{model_name} - Attaques", attacks_detected, f"{attack_rate:.1f}%")
        
        # Visualisation des résultats
        st.subheader("📈 Visualisation des résultats")
        
        # Graphique de distribution des probabilités
        fig = go.Figure()
        
        for model_name, pred_data in predictions.items():
            fig.add_trace(go.Histogram(
                x=pred_data['probabilities'],
                name=f'{model_name}',
                opacity=0.7,
                nbinsx=30
            ))
        
        fig.update_layout(
            title="Distribution des probabilités d'attaque",
            xaxis_title="Probabilité d'attaque",
            yaxis_title="Quantité",
            barmode='overlay'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Affichage des résultats détaillés
        st.subheader("📋 Résultats détaillés")
        
        # Filtres
        show_attacks_only = st.checkbox("Afficher uniquement les attaques")
        
        display_columns = ['packet_size', 'duration', 'src_port', 'dst_port']
        for model_name in predictions.keys():
            display_columns.extend([f'{model_name}_prediction', f'{model_name}_probability'])
        
        # Colonnes disponibles dans les données
        available_columns = [col for col in display_columns if col in results_df.columns]
        
        filtered_df = results_df[available_columns]
        
        if show_attacks_only:
            # Afficher les enregistrements où au moins un modèle a prédit une attaque
            attack_mask = False
            for model_name in predictions.keys():
                pred_col = f'{model_name}_prediction'
                if pred_col in filtered_df.columns:
                    attack_mask = attack_mask | (filtered_df[pred_col] == 1)
            
            if attack_mask is not False:
                filtered_df = filtered_df[attack_mask]
        
        st.dataframe(filtered_df, use_container_width=True)

def dashboard_page():
    st.title("📊 Tableau de Bord")
    
    if not cyber_model.is_trained:
        st.error("❌ Modèles non entraînés ! Rendez-vous sur la page 'Entraînement des modèles'.")
        return
    
    # Créer des données de test pour la démonstration
    if st.button("🔄 Actualiser les données"):
        demo_data = cyber_model.create_sample_data(1000)
        predictions = cyber_model.predict(demo_data)
        
        if predictions:
            st.subheader("🎯 Statistiques de détection (1000 derniers enregistrements)")
            
            # Métriques principales
            col1, col2, col3, col4 = st.columns(4)
            
            total_records = len(demo_data)
            normal_count = sum(demo_data['is_attack'] == 0)
            attack_count = sum(demo_data['is_attack'] == 1)
            
            with col1:
                st.metric("Total d'enregistrements", total_records)
            with col2:
                st.metric("Trafic normal", normal_count, f"{normal_count/total_records*100:.1f}%")
            with col3:
                st.metric("Attaques", attack_count, f"{attack_count/total_records*100:.1f}%")
            with col4:
                rf_accuracy = sum(predictions['Random Forest']['predictions'] == demo_data['is_attack']) / total_records
                st.metric("Précision RF", f"{rf_accuracy:.3f}", f"{rf_accuracy*100:.1f}%")
            
            # Graphiques
            col1, col2 = st.columns(2)
            
            with col1:
                # Diagramme circulaire des types de trafic
                fig = px.pie(
                    values=[normal_count, attack_count],
                    names=['Normal', 'Attaques'],
                    title="Distribution du trafic"
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Graphique des types d'attaques
                if 'attack_type' in demo_data.columns:
                    attack_counts = demo_data['attack_type'].value_counts()
                    fig = px.bar(
                        x=attack_counts.index,
                        y=attack_counts.values,
                        title="Types d'attaques"
                    )
                    fig.update_xaxes(title="Type d'attaque")
                    fig.update_yaxes(title="Quantité")
                    st.plotly_chart(fig, use_container_width=True)
            
            # Série temporelle (simulation)
            st.subheader("⏰ Attaques dans le temps (simulation)")
            
            # Créer des données temporelles
            time_data = pd.DataFrame({
                'time': pd.date_range(start='2024-01-01', periods=100, freq='H'),
                'attacks': np.random.poisson(2, 100)
            })
            
            fig = px.line(time_data, x='time', y='attacks', title="Nombre d'attaques au fil du temps")
            st.plotly_chart(fig, use_container_width=True)

# Barre latérale de navigation
def sidebar():
    st.sidebar.title("🛡️ AI CyberGuard")
    st.sidebar.markdown("---")
    
    pages = {
        "🏠 Accueil": main_page,
        "🎯 Entraînement des modèles": training_page,
        "🔍 Détection des attaques": detection_page,
        "📊 Tableau de bord": dashboard_page
    }
    
    selected_page = st.sidebar.selectbox("Sélectionnez une page", list(pages.keys()))
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Statut du système")
    st.sidebar.write(f"**TensorFlow:** {'✅' if TENSORFLOW_AVAILABLE else '❌'}")
    st.sidebar.write(f"**Modèles:** {'✅ Entraînés' if cyber_model.is_trained else '❌ Non entraînés'}")
    
    return pages[selected_page]

# Lancement de l'application
def main():
    selected_page = sidebar()
    selected_page()
    
    # Pied de page
    st.markdown("---")
    st.markdown("🛡️ **AI CyberGuard** - Système de détection de cyberattaques utilisant l'IA")

if __name__ == "__main__":
    main()
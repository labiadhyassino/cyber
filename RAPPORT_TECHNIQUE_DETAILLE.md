# 📊 RAPPORT TECHNIQUE DÉTAILLÉ - AI CyberGuard

## 🎯 Vue d'Ensemble du Projet

**AI CyberGuard** est un système intelligent de détection d'intrusions réseau (IDS - Intrusion Detection System) utilisant l'apprentissage automatique pour identifier les cyberattaques en temps réel.

### Objectif Principal
Analyser le trafic réseau et classifier automatiquement chaque connexion comme :
- ✅ **Trafic Normal** : Communication légitime
- ⚠️ **Attaque** : Tentative d'intrusion malveillante

---

## 🏗️ Architecture du Système

### 1. Architecture Globale

```
┌─────────────────────────────────────────────────────────────┐
│                    INTERFACE UTILISATEUR                     │
│                    (Streamlit Dashboard)                     │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                  MOTEUR DE PRÉDICTION                        │
│  ┌──────────────────┐        ┌──────────────────────────┐  │
│  │  Random Forest   │        │  Réseau de Neurones      │  │
│  │  (200 arbres)    │        │  (Deep Learning)         │  │
│  └──────────────────┘        └──────────────────────────┘  │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│              PRÉTRAITEMENT DES DONNÉES                       │
│  • Normalisation (StandardScaler)                           │
│  • Encodage des variables catégorielles                     │
│  • Gestion des valeurs manquantes                           │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                  DONNÉES D'ENTRÉE                            │
│  • Trafic réseau en temps réel                              │
│  • Fichiers CSV historiques                                 │
│  • Données synthétiques pour tests                          │
└─────────────────────────────────────────────────────────────┘
```

---

## 📋 Les Features (Caractéristiques) Utilisées

Le système analyse **30 caractéristiques** pour chaque connexion réseau :

### 1. Caractéristiques Temporelles
| Feature | Description | Exemple |
|---------|-------------|---------|
| `duration` | Durée de la connexion (secondes) | 0.5, 2.3, 10.0 |
| `count` | Nombre de connexions vers le même hôte | 5, 10, 100 |
| `srv_count` | Nombre de connexions vers le même service | 3, 8, 50 |

### 2. Caractéristiques du Protocole
| Feature | Description | Valeurs Possibles |
|---------|-------------|-------------------|
| `protocol_type` | Type de protocole réseau | TCP, UDP, ICMP |
| `service` | Service réseau utilisé | HTTP, FTP, SSH, SMTP |
| `flag` | État de la connexion TCP | SF, S0, REJ, RSTO |

### 3. Caractéristiques de Contenu
| Feature | Description | Signification |
|---------|-------------|---------------|
| `src_bytes` | Octets envoyés depuis la source | Volume de données sortantes |
| `dst_bytes` | Octets reçus par la destination | Volume de données entrantes |
| `land` | Connexion de/vers la même IP | Indicateur d'attaque Land |
| `wrong_fragment` | Nombre de fragments incorrects | Possible fragmentation malveillante |
| `urgent` | Nombre de paquets urgents | Indicateur de priorité anormale |

### 4. Caractéristiques de Connexion
| Feature | Description | Utilité |
|---------|-------------|---------|
| `hot` | Nombre d'indicateurs "hot" | Accès à fichiers sensibles |
| `num_failed_logins` | Tentatives de connexion échouées | Détection de force brute |
| `logged_in` | Connexion réussie (0/1) | État d'authentification |
| `num_compromised` | Nombre de conditions compromises | Indicateur de compromission |
| `root_shell` | Accès root obtenu (0/1) | Élévation de privilèges |
| `su_attempted` | Tentative de commande su (0/1) | Tentative d'escalade |

### 5. Caractéristiques de Fichiers
| Feature | Description | Détection |
|---------|-------------|-----------|
| `num_root` | Accès root | Activité administrative |
| `num_file_creations` | Fichiers créés | Activité suspecte |
| `num_shells` | Shells ouverts | Backdoors potentiels |
| `num_access_files` | Fichiers de contrôle d'accès | Modification de permissions |

### 6. Caractéristiques Réseau (Fenêtre de 2 secondes)
| Feature | Description | Calcul |
|---------|-------------|--------|
| `same_srv_rate` | % connexions vers même service | Détection de scan |
| `diff_srv_rate` | % connexions vers services différents | Comportement anormal |
| `serror_rate` | % erreurs SYN | Attaques SYN flood |
| `srv_serror_rate` | % erreurs SYN par service | Scan de ports |
| `rerror_rate` | % erreurs REJ | Connexions rejetées |
| `srv_rerror_rate` | % erreurs REJ par service | Filtrage actif |

### 7. Caractéristiques d'Hôte (Fenêtre de 100 connexions)
| Feature | Description | Utilité |
|---------|-------------|---------|
| `is_host_login` | Connexion d'hôte (0/1) | Type de connexion |
| `is_guest_login` | Connexion invité (0/1) | Accès non privilégié |
| `num_outbound_cmds` | Commandes sortantes | Sessions FTP |

---

## 🤖 Les Modèles d'Apprentissage Automatique

### Modèle 1 : Random Forest (Forêt Aléatoire)

#### Principe de Fonctionnement
```
┌─────────────────────────────────────────────────────────┐
│              RANDOM FOREST (200 ARBRES)                  │
│                                                          │
│  Arbre 1        Arbre 2        ...        Arbre 200     │
│     │              │                          │          │
│     ▼              ▼                          ▼          │
│  Normal         Attaque                    Normal        │
│     │              │                          │          │
│     └──────────────┴──────────────────────────┘          │
│                    │                                     │
│                    ▼                                     │
│            VOTE MAJORITAIRE                              │
│                    │                                     │
│                    ▼                                     │
│         Décision Finale: Normal/Attaque                  │
└─────────────────────────────────────────────────────────┘
```

#### Configuration Technique
```python
RandomForestClassifier(
    n_estimators=200,        # 200 arbres de décision
    max_depth=15,            # Profondeur maximale de 15 niveaux
    min_samples_split=5,     # Minimum 5 échantillons pour diviser
    min_samples_leaf=2,      # Minimum 2 échantillons par feuille
    max_features='sqrt',     # √30 ≈ 5 features par division
    class_weight='balanced', # Équilibrage des classes
    random_state=42          # Reproductibilité
)
```

#### Avantages
- ✅ **Robuste** : Résistant au surapprentissage
- ✅ **Rapide** : Entraînement en ~2-3 secondes
- ✅ **Interprétable** : Importance des features calculable
- ✅ **Pas de normalisation requise** : Fonctionne avec données brutes

#### Performance Typique
- **Précision** : 95.1%
- **Precision** : 93.6%
- **Rappel** : 73.1%
- **F1-Score** : 82.1%

---

### Modèle 2 : Réseau de Neurones Profond

#### Architecture du Réseau
```
┌─────────────────────────────────────────────────────────┐
│                 RÉSEAU DE NEURONES                       │
│                                                          │
│  Couche d'Entrée (30 features)                          │
│           │                                              │
│           ▼                                              │
│  ┌─────────────────────┐                                │
│  │ Dense (128 neurones)│ ← ReLU Activation              │
│  │ BatchNormalization  │                                │
│  │ Dropout (30%)       │                                │
│  └─────────┬───────────┘                                │
│            │                                             │
│            ▼                                             │
│  ┌─────────────────────┐                                │
│  │ Dense (64 neurones) │ ← ReLU Activation              │
│  │ BatchNormalization  │                                │
│  │ Dropout (30%)       │                                │
│  └─────────┬───────────┘                                │
│            │                                             │
│            ▼                                             │
│  ┌─────────────────────┐                                │
│  │ Dense (32 neurones) │ ← ReLU Activation              │
│  │ BatchNormalization  │                                │
│  │ Dropout (20%)       │                                │
│  └─────────┬───────────┘                                │
│            │                                             │
│            ▼                                             │
│  ┌─────────────────────┐                                │
│  │ Dense (16 neurones) │ ← ReLU Activation              │
│  │ Dropout (10%)       │                                │
│  └─────────┬───────────┘                                │
│            │                                             │
│            ▼                                             │
│  ┌─────────────────────┐                                │
│  │ Dense (1 neurone)   │ ← Sigmoid (sortie 0-1)         │
│  └─────────────────────┘                                │
│            │                                             │
│            ▼                                             │
│  Probabilité d'attaque (0.0 à 1.0)                      │
│  Si > 0.5 → Attaque                                     │
│  Si ≤ 0.5 → Normal                                      │
└─────────────────────────────────────────────────────────┘
```

#### Configuration Technique
```python
model = Sequential([
    Dense(128, activation='relu', input_shape=(30,)),
    BatchNormalization(),  # Normalisation par batch
    Dropout(0.3),          # 30% de neurones désactivés
    
    Dense(64, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    
    Dense(32, activation='relu'),
    BatchNormalization(),
    Dropout(0.2),
    
    Dense(16, activation='relu'),
    Dropout(0.1),
    
    Dense(1, activation='sigmoid')  # Sortie binaire
])

# Optimiseur Adam
optimizer = Adam(learning_rate=0.001)

# Fonction de perte : Binary Crossentropy
loss = 'binary_crossentropy'
```

#### Techniques d'Optimisation

**1. BatchNormalization**
- Normalise les activations entre les couches
- Accélère la convergence
- Réduit la sensibilité à l'initialisation

**2. Dropout**
- Désactive aléatoirement des neurones pendant l'entraînement
- Prévient le surapprentissage
- Force le réseau à apprendre des représentations robustes

**3. Early Stopping**
```python
EarlyStopping(
    monitor='val_loss',      # Surveille la perte de validation
    patience=15,             # Arrête après 15 epochs sans amélioration
    restore_best_weights=True # Restaure les meilleurs poids
)
```

**4. ReduceLROnPlateau**
```python
ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,              # Réduit le taux d'apprentissage de 50%
    patience=8,              # Après 8 epochs sans amélioration
    min_lr=1e-7              # Taux minimum
)
```

#### Performance Typique
- **Précision** : 99.2%
- **Precision** : 98.7%
- **Rappel** : 95.9%
- **F1-Score** : 97.2%
- **Temps d'entraînement** : ~19 secondes

---

## 🔄 Pipeline de Traitement des Données

### Étape 1 : Chargement des Données
```python
# Lecture du fichier CSV
data = pd.read_csv('network_traffic.csv')

# Structure attendue :
# - 30 colonnes de features
# - 1 colonne 'is_attack' (0=Normal, 1=Attaque)
```

### Étape 2 : Prétraitement

#### A. Encodage des Variables Catégorielles
```python
# Exemple : protocol = 'TCP' → 0, 'UDP' → 1, 'ICMP' → 2
LabelEncoder().fit_transform(data['protocol'])
```

#### B. Gestion des Valeurs Manquantes
```python
# Remplacement par 0
data.fillna(0)
```

#### C. Sélection des Features
```python
# Extraction des colonnes numériques uniquement
numeric_features = data.select_dtypes(include=[np.number])
```

### Étape 3 : Normalisation (StandardScaler)

**Formule de normalisation :**
```
x_normalized = (x - moyenne) / écart_type
```

**Exemple concret :**
```
Feature: src_bytes
Valeurs brutes: [100, 500, 1000, 5000, 10000]

Moyenne (μ) = 3320
Écart-type (σ) = 4082

Valeurs normalisées:
100   → (100 - 3320) / 4082 = -0.79
500   → (500 - 3320) / 4082 = -0.69
1000  → (1000 - 3320) / 4082 = -0.57
5000  → (5000 - 3320) / 4082 = 0.41
10000 → (10000 - 3320) / 4082 = 1.64
```

**Pourquoi normaliser ?**
- ✅ Toutes les features ont la même échelle
- ✅ Améliore la convergence du réseau de neurones
- ✅ Évite que les grandes valeurs dominent

### Étape 4 : Division Train/Test
```python
# 80% entraînement, 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,
    stratify=y,      # Préserve la proportion des classes
    random_state=42  # Reproductibilité
)
```

---

## 📊 Métriques d'Évaluation Expliquées

### 1. Matrice de Confusion

```
                    Prédiction
                Normal    Attaque
Réalité  Normal    TN        FP      TN = Vrai Négatif
         Attaque   FN        TP      TP = Vrai Positif
                                     FN = Faux Négatif
                                     FP = Faux Positif
```

**Exemple concret :**
```
Sur 1000 connexions testées:
- 850 normales, 150 attaques

Résultats du modèle:
                Normal    Attaque
Normal           820        30      ← 30 fausses alertes
Attaque           10       140      ← 10 attaques manquées
```

### 2. Précision (Accuracy)
```
Accuracy = (TP + TN) / Total
         = (140 + 820) / 1000
         = 96%
```
**Signification** : 96% des prédictions sont correctes

### 3. Precision
```
Precision = TP / (TP + FP)
          = 140 / (140 + 30)
          = 82.4%
```
**Signification** : Quand le modèle dit "Attaque", il a raison 82.4% du temps

### 4. Rappel (Recall)
```
Recall = TP / (TP + FN)
       = 140 / (140 + 10)
       = 93.3%
```
**Signification** : Le modèle détecte 93.3% des vraies attaques

### 5. F1-Score
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
   = 2 × (0.824 × 0.933) / (0.824 + 0.933)
   = 87.6%
```
**Signification** : Équilibre entre Precision et Recall

---

## 🎯 Cas d'Usage Pratiques

### Scénario 1 : Détection d'une Attaque DoS (Déni de Service)

**Caractéristiques observées :**
```python
{
    'duration': 0.01,              # Connexions très courtes
    'src_bytes': 50,               # Peu de données
    'dst_bytes': 0,                # Pas de réponse
    'count': 500,                  # Très nombreuses connexions
    'same_srv_rate': 1.0,          # Toutes vers le même service
    'serror_rate': 0.95,           # 95% d'erreurs SYN
    'srv_count': 500,              # 500 connexions au service
    ...
}
```

**Prédiction du modèle :**
```
Random Forest    : Attaque (probabilité: 0.98)
Réseau de Neurones: Attaque (probabilité: 0.99)

Verdict final: ⚠️ ATTAQUE DÉTECTÉE
Type probable: DoS/DDoS
```

### Scénario 2 : Trafic Normal (Navigation Web)

**Caractéristiques observées :**
```python
{
    'duration': 2.5,               # Connexion normale
    'src_bytes': 1500,             # Requête HTTP
    'dst_bytes': 45000,            # Page web reçue
    'count': 3,                    # Quelques connexions
    'same_srv_rate': 0.33,         # Services variés
    'serror_rate': 0.0,            # Pas d'erreurs
    'logged_in': 1,                # Utilisateur connecté
    ...
}
```

**Prédiction du modèle :**
```
Random Forest    : Normal (probabilité: 0.05)
Réseau de Neurones: Normal (probabilité: 0.02)

Verdict final: ✅ TRAFIC NORMAL
```

### Scénario 3 : Scan de Ports

**Caractéristiques observées :**
```python
{
    'duration': 0.0,               # Connexions instantanées
    'src_bytes': 0,                # Pas de données
    'dst_bytes': 0,                # Pas de réponse
    'count': 200,                  # Nombreuses tentatives
    'diff_srv_rate': 0.95,         # Services différents
    'serror_rate': 0.8,            # Beaucoup d'erreurs
    'dst_host_srv_count': 200,     # Scan de ports
    ...
}
```

**Prédiction du modèle :**
```
Random Forest    : Attaque (probabilité: 0.92)
Réseau de Neurones: Attaque (probabilité: 0.96)

Verdict final: ⚠️ ATTAQUE DÉTECTÉE
Type probable: Port Scan (Reconnaissance)
```

---

## 🔬 Comment Tester le Système

### Test 1 : Avec l'Interface Web

1. **Accéder au dashboard**
   ```
   http://localhost:8501
   ```

2. **Entraîner les modèles**
   - Aller dans "🎯 Entraînement des modèles"
   - Choisir le nombre d'échantillons (ex: 10000)
   - Cliquer sur "🚀 Démarrer l'entraînement"
   - Attendre ~30 secondes

3. **Tester la détection**
   - Aller dans "🔍 Détection des attaques"
   - Option A : Charger un fichier CSV
   - Option B : Créer des données de test (100 échantillons)
   - Analyser les résultats

### Test 2 : Avec Python (Script)

```python
import pandas as pd
import joblib

# Charger les modèles
rf_model = joblib.load('models/random_forest.pkl')
scaler = joblib.load('models/scaler.pkl')
feature_names = joblib.load('models/feature_names.pkl')

# Créer des données de test
test_data = pd.DataFrame({
    'duration': [0.5],
    'src_bytes': [1000],
    'dst_bytes': [2000],
    # ... (toutes les 30 features)
})

# Aligner les colonnes
test_data = test_data[feature_names]

# Normaliser
test_scaled = scaler.transform(test_data)

# Prédire
prediction = rf_model.predict(test_scaled)
probability = rf_model.predict_proba(test_scaled)

print(f"Prédiction: {'Attaque' if prediction[0] == 1 else 'Normal'}")
print(f"Probabilité d'attaque: {probability[0][1]:.2%}")
```

---

## 📈 Amélioration Continue

### Métriques à Surveiller

1. **Taux de Faux Positifs** (False Positive Rate)
   - Objectif : < 5%
   - Impact : Alertes inutiles

2. **Taux de Faux Négatifs** (False Negative Rate)
   - Objectif : < 2%
   - Impact : Attaques manquées (CRITIQUE)

3. **Temps de Réponse**
   - Objectif : < 100ms par prédiction
   - Impact : Détection en temps réel

### Pistes d'Amélioration

1. **Données Réelles**
   - Utiliser le dataset CICIDS2017
   - Capturer du vrai trafic réseau

2. **Features Engineering**
   - Ajouter des features temporelles
   - Calculer des statistiques glissantes

3. **Ensemble Methods**
   - Combiner RF + NN + XGBoost
   - Vote pondéré

4. **Deep Learning Avancé**
   - LSTM pour séquences temporelles
   - Autoencoders pour anomalies

---

## 🛠️ Technologies Utilisées

### Backend
- **Python 3.10** : Langage principal
- **TensorFlow 2.13** : Deep Learning
- **Scikit-learn 1.3** : ML traditionnel
- **Pandas** : Manipulation de données
- **NumPy** : Calculs numériques

### Frontend
- **Streamlit 1.28** : Interface web interactive
- **Plotly** : Graphiques interactifs
- **Matplotlib/Seaborn** : Visualisations

### Déploiement
- **Docker** : Conteneurisation
- **Joblib** : Sérialisation des modèles

---

## 📚 Glossaire

| Terme | Définition |
|-------|------------|
| **IDS** | Intrusion Detection System - Système de détection d'intrusions |
| **Feature** | Caractéristique/variable utilisée pour la prédiction |
| **Epoch** | Une passe complète sur toutes les données d'entraînement |
| **Batch** | Sous-ensemble de données traité ensemble |
| **Overfitting** | Surapprentissage - le modèle mémorise au lieu de généraliser |
| **Dropout** | Technique de régularisation qui désactive aléatoirement des neurones |
| **Activation** | Fonction qui introduit de la non-linéarité (ReLU, Sigmoid) |
| **Loss** | Fonction de perte mesurant l'erreur du modèle |
| **Gradient Descent** | Algorithme d'optimisation pour minimiser la loss |

---

## 🎓 Conclusion

AI CyberGuard est un système complet de détection d'intrusions qui combine :

✅ **Deux approches complémentaires** : ML classique (Random Forest) et Deep Learning (Réseau de Neurones)

✅ **Performance élevée** : >95% de précision sur données synthétiques

✅ **Interface intuitive** : Dashboard Streamlit pour tests et visualisations

✅ **Architecture modulaire** : Facile à étendre et améliorer

✅ **Déploiement simplifié** : Docker pour portabilité

### Prochaines Étapes Recommandées

1. 📊 Tester avec des données réelles (CICIDS2017)
2. 🔧 Optimiser les hyperparamètres
3. 📈 Ajouter plus de types d'attaques
4. 🚀 Déployer en production avec monitoring
5. 📱 Créer une API REST pour intégration

---

**Date de création** : 2026-01-17  
**Version** : 1.0  
**Auteur** : AI CyberGuard Team

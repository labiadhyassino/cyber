# 🛡️ AI CyberGuard - Système de Détection d'Intrusions Réseau par ML

Un projet éducatif d'apprentissage automatique démontrant la détection de menaces de cybersécurité en utilisant des méthodes d'ensemble.

## 📊 Performance Actuelle

| Modèle | Précision | Précision | Rappel | Score F1 |
|-------|----------|-----------|--------|----------|
| Random Forest | 95,1% | 93,6% | 73,1% | 82,1% |
| Réseau de Neurones | 99,2% | 98,7% | 95,9% | 97,2% |

*Résultats sur un jeu de données synthétique (15 000 échantillons)*

## 🎯 Fonctionnalités

- **Architecture ML Double**: Random Forest + Réseau de Neurones Profond
- **Tableau de Bord Interactif**: Visualisation en temps réel avec Streamlit
- **Entraînement Automatisé**: Pipeline complet des données au déploiement
- **Comparaison de Modèles**: Analyse de performance côte à côte
- **Capacités d'Export**: Sauvegarde des modèles entraînés et des rapports

## 🛠️ Stack Technique

- **Python 3.10**
- **TensorFlow 2.13** - Implémentation du réseau de neurones
- **Scikit-learn 1.3** - Modèles ML traditionnels
- **Streamlit 1.28** - Interface web
- **Pandas/NumPy** - Traitement des données

## 📁 Structure du Projet
```
AI_CyberGuard/
├── dashboard.py              # Application Streamlit principale
├── src/
│   ├── train_model.py        # Pipeline d'entraînement des modèles
│   ├── data_generator.py     # Génération de données synthétiques
│   └── analyzer.py           # Utilitaires d'analyse des données
├── models/                   # Fichiers de modèles entraînés
│   ├── random_forest.pkl
│   ├── neural_network.h5
│   └── scaler.pkl
├── images/                   # Visualisations et graphiques
├── reports/                  # Rapports générés
├── data/                     # Stockage des données
└── notebooks/                # Notebooks Jupyter pour l'analyse
```

## 🚀 Installation

### Prérequis

- Python 3.10 ou supérieur
- Gestionnaire de paquets pip
- 4GB+ RAM recommandés

### Configuration

1. **Cloner le dépôt**
```bash
git clone https://github.com/Nurmuhammedcoder/AI_CyberGuard.git
cd AI_CyberGuard
```

2. **Créer un environnement virtuel**
```bash
python -m venv cyber_env

# Windows
cyber_env\Scripts\activate

# Linux/macOS
source cyber_env/bin/activate
```

3. **Installer les dépendances**
```bash
pip install -r requirements.txt
```

## 💻 Utilisation

### Avec Docker (Recommandé)
```bash
# Construire l'image
docker build -t ai-cyberguard .

# Lancer le conteneur
docker run -d -p 8501:8501 --name cyberguard ai-cyberguard
```

Ouvrir le navigateur à `http://localhost:8501`

### Sans Docker
```bash
streamlit run dashboard.py
```

### Entraînement des Modèles
```bash
cd src
python train_model.py
```

Ceci va :
- Générer des données d'entraînement synthétiques
- Entraîner les modèles Random Forest et Réseau de Neurones
- Créer des visualisations
- Sauvegarder les modèles dans le répertoire `models/`
- Générer des rapports de performance

### Fonctionnalités du Tableau de Bord

- **Accueil** - Vue d'ensemble et statut du système
- **Entraînement des Modèles** - Interface d'entraînement interactive
- **Détection des Attaques** - Analyse des menaces en temps réel
- **Tableau de Bord** - Métriques de performance et visualisations

## 📈 Détails des Modèles

### Classificateur Random Forest

- 200 arbres de décision
- Poids de classe équilibrés
- Profondeur max : 15
- Temps d'entraînement : ~2,4 secondes

### Réseau de Neurones

- Architecture : 128→64→32→16→1 neurones
- Activation : ReLU + Sortie Sigmoid
- Optimiseur : Adam (lr=0.001)
- Régularisation : Dropout + BatchNormalization
- Temps d'entraînement : ~19 secondes

## 🎓 Objectif Éducatif

Ce projet est conçu à des fins d'apprentissage et de démonstration. Il utilise des données synthétiques pour simuler des modèles de trafic réseau et des comportements d'attaque.

### Limitations Actuelles

- **Données Synthétiques** : Utilise des données générées, pas de captures réseau réelles
- **Fonctionnalités Simplifiées** : 30 caractéristiques numériques vs scénarios complexes du monde réel
- **Classification Binaire** : Normal vs Attaque (les systèmes réels nécessitent multi-classe)
- **Pas de Traitement en Temps Réel** : Traitement par lots uniquement
- **Portée Éducative** : Non prêt pour la production

## 🗺️ Feuille de Route du Développement

### Phase 1 (Terminée)
- ✅ Implémentation des modèles ML de base
- ✅ Tableau de bord Streamlit
- ✅ Pipeline d'entraînement des modèles
- ✅ Système de visualisation

### Phase 2 (En Cours)
- 🔄 Intégration du jeu de données CICIDS2017
- 🔄 Classification multi-classe des attaques
- 🔄 Framework de validation statistique
- 🔄 Tutoriels Jupyter notebook

### Phase 3 (Planifiée)
- 📋 Traitement de fichiers PCAP en temps réel
- 📋 API REST pour l'inférence de modèles
- 📋 Conteneurisation Docker (En cours)
- 📋 Analyse comparative avec les IDS existants

## 📊 Visualisations de Performance

Le projet génère plusieurs visualisations :

- Matrices de confusion
- Graphiques de l'historique d'entraînement
- Graphiques d'importance des caractéristiques
- Graphiques de comparaison des modèles

Toutes sauvegardées dans le répertoire `images/`.

## 🤝 Contribution

C'est un projet éducatif. Les suggestions et améliorations sont les bienvenues !

1. Fork le dépôt
2. Créer une branche de fonctionnalité
3. Apporter vos modifications
4. Soumettre une pull request

## 📝 Licence

Licence MIT - voir le fichier LICENSE pour plus de détails

## 🔗 Ressources

- [Jeu de données CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html)
- [Documentation Scikit-learn](https://scikit-learn.org/)
- [Guide TensorFlow Keras](https://www.tensorflow.org/guide/keras)

## 👤 Auteur

**Nurmukhammed**

- GitHub: [@Nurmuhammedcoder](https://github.com/Nurmuhammedcoder)
- Email: nekulov@internet.ru

## 🙏 Remerciements

- Inspiration du jeu de données : Institut Canadien pour la Cybersécurité
- Frameworks ML : Équipes TensorFlow et Scikit-learn
- Streamlit pour d'excellents outils de visualisation

---

⭐ **Si vous trouvez ce projet utile, merci de lui donner une étoile !**

⚠️ **Avertissement** : Ceci est un projet éducatif. Non destiné aux applications de cybersécurité en production.

# 🏛️ Rosetta Stone Project

Développement d'un outil de traduction français-anglais utilisant les réseaux de neurones récurrents (RNN).

## 📋 Documentation du projet

- **[Planning Kanban](./PLANNING_KANBAN.md)** - Vue Kanban des tâches à réaliser
- **[Planning Scrum](./PLANNING_SCRUM.md)** - Organisation en sprints avec user stories
- **[Task Breakdown Structure](./TASK_BREAKDOWN.md)** - Décomposition hiérarchique détaillée

## 🎯 Objectifs du projet

1. **Veille scientifique** sur les réseaux de neurones récurrents
2. **Développement de prototypes** RNN, LSTM et GRU pour la traduction
3. **Création d'une application web** Flask avec interface utilisateur
4. **Déploiement** sur PythonAnywhere avec intégration Hugging Face

## 🚀 Livrables attendus

- ✅ Présentation complète du travail réalisé
- ✅ Repository GitHub organisé et documenté
- ✅ Notebook final avec le meilleur modèle
- ✅ Application Flask déployée et fonctionnelle

## 📊 Structure du projet

```bash
Rosetta/
├── doc/                    # Documentation source
├── notebooks/              # Notebooks de développement
├── src/                    # Code source
├── data/                   # Données et vocabulaires
├── models/                 # Modèles entraînés
├── app/                    # Application Flask
└── tests/                  # Tests unitaires
```

## ⚙️ Installation

Depuis le répertoire local
```bash
uv pip install .
```
ou
```bash
make install
```

Depuis le répertoire local en mode dev
```bash
uv pip install -e .
```
ou
```bash
make install-dev
```


## 🛠️ Tests unitaires
Depuis le répertoire local
```bash
pytest
```
ou
```bash
make test
```





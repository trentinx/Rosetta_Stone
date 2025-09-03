# Planning Kanban - Projet Rosetta Stone

## Vue d'ensemble du projet
**Objectif** : Développer un outil de traduction français-anglais utilisant les réseaux de neurones récurrents (RNN) et le déployer via une application Flask.

**Durée estimée** : 6-8 semaines

---

## 📋 BACKLOG

### 🔬 Phase 1: Veille Scientifique (Semaine 1-2)
- [ ] **T001** - Recherche sur les réseaux de neurones à propagation avant
- [ ] **T002** - Étude du fonctionnement des RNN et différences avec les réseaux feedforward
- [ ] **T003** - Analyse des cas d'usage : MLP vs CNN vs RNN
- [ ] **T004** - Identification des différents types de RNN avec illustrations
- [ ] **T005** - Étude des problèmes Exploding/Vanishing Gradients et solutions
- [ ] **T006** - Analyse des limites et désavantages des RNN
- [ ] **T007** - Recherche sur les architectures avancées (LSTM, GRU)

### 📊 Phase 2: Données et Préparation (Semaine 2-3)
- [ ] **T008** - Recherche et acquisition du dataset français-anglais
- [ ] **T009** - Analyse exploratoire des données (mots les plus fréquents)
- [ ] **T010** - Création de visualisations (histogrammes, nuages de mots)
- [ ] **T011** - Conception du pipeline de prétraitement
- [ ] **T012** - Implémentation du preprocessing (tokenization, stemming, etc.)
- [ ] **T013** - Construction des vocabulaires français et anglais
- [ ] **T014** - Étude et implémentation du Word Embedding

### 🤖 Phase 3: Modélisation et Prototypage (Semaine 3-5)
- [ ] **T015** - Étude et implémentation du Seq2Seq
- [ ] **T016** - Développement du prototype RNN basique
- [ ] **T017** - Développement du prototype LSTM
- [ ] **T018** - Développement du prototype GRU
- [ ] **T019** - Comparaison des performances (accuracy vs epochs)
- [ ] **T020** - Optimisation du pipeline de prétraitement
- [ ] **T021** - Tests de prédiction et validation
- [ ] **T022** - Sélection du meilleur modèle

### 🌐 Phase 4: Déploiement et Application (Semaine 5-6)
- [ ] **T023** - Développement de l'application Flask
- [ ] **T024** - Intégration des Transformers Hugging Face
- [ ] **T025** - Tests de l'API et interface utilisateur
- [ ] **T026** - Déploiement sur PythonAnywhere
- [ ] **T027** - Tests de l'application déployée

### 📝 Phase 5: Documentation et Présentation (Semaine 6-8)
- [ ] **T028** - Création du notebook final optimisé
- [ ] **T029** - Nettoyage et documentation du repository GitHub
- [ ] **T030** - Préparation de la présentation (slides)
- [ ] **T031** - Rédaction de la conclusion et analyse des difficultés
- [ ] **T032** - Préparation de la démonstration finale

---

## 🚀 EN COURS

*Aucune tâche en cours actuellement*

---

## ✅ TERMINÉ

*Aucune tâche terminée actuellement*

---

## 🔄 EN RÉVISION

*Aucune tâche en révision actuellement*

---

## 📋 NOTES DE PLANIFICATION

### Priorités
1. **P1 (Critique)** : Veille scientifique complète - base du projet
2. **P2 (Haute)** : Acquisition et préparation des données
3. **P3 (Moyenne)** : Développement des prototypes
4. **P4 (Basse)** : Optimisations et améliorations

### Dépendances clés
- T008 → T009-T014 (les données sont nécessaires pour l'analyse)
- T001-T007 → T015-T022 (la veille guide l'implémentation)
- T022 → T023-T027 (le meilleur modèle est intégré dans l'app)
- T027 → T028-T032 (l'app finale permet la documentation complète)

### Ressources nécessaires
- **Datasets** : Corpus parallèle français-anglais
- **Outils** : Python, TensorFlow/PyTorch, Flask, Hugging Face
- **Plateformes** : GitHub, PythonAnywhere, Trello
- **Documentation** : Jupyter Notebooks, Markdown

### Livrables attendus
1. **Présentation** : Slides résumant tout le travail
2. **Code** : Repository GitHub avec notebook optimisé et script Flask
3. **Application** : Outil de traduction déployé et fonctionnel
4. **Documentation** : README complet et organisation du projet

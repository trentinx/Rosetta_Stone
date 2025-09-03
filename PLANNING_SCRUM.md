# Planning Scrum - Projet Rosetta Stone

## 📊 INFORMATIONS GÉNÉRALES

**Nom du projet** : Rosetta Stone - Outil de traduction FR-EN avec RNN  
**Product Owner** : Équipe pédagogique  
**Scrum Master** : À définir dans l'équipe  
**Équipe de développement** : À définir  
**Durée totale** : 6-8 semaines  
**Durée des sprints** : 2 semaines  

---

## 🎯 PRODUCT BACKLOG

### Epic 1: Recherche et Veille Scientifique
**Valeur métier** : Compréhension fondamentale des RNN pour une implémentation réussie

| ID | User Story | Story Points | Priorité | Critères d'acceptation |
|----|------------|--------------|----------|------------------------|
| US001 | En tant que développeur, je veux comprendre les réseaux feedforward pour différencier avec les RNN | 3 | Haute | Documentation complète avec schémas |
| US002 | En tant que développeur, je veux maîtriser le fonctionnement des RNN | 5 | Haute | Explication claire du flux d'information |
| US003 | En tant que développeur, je veux connaître les cas d'usage de MLP/CNN/RNN | 2 | Moyenne | Tableau comparatif avec exemples |
| US004 | En tant que développeur, je veux identifier les types de RNN | 3 | Haute | Illustrations et exemples pour chaque type |
| US005 | En tant que développeur, je veux comprendre les problèmes de gradients | 5 | Haute | Solutions documentées et justifiées |
| US006 | En tant que développeur, je veux connaître les limites des RNN | 2 | Moyenne | Liste exhaustive avec explications |
| US007 | En tant que développeur, je veux étudier LSTM et GRU | 8 | Haute | Architecture détaillée de chaque modèle |

### Epic 2: Gestion et Préparation des Données
**Valeur métier** : Données de qualité pour un modèle performant

| ID | User Story | Story Points | Priorité | Critères d'acceptation |
|----|------------|--------------|----------|------------------------|
| US008 | En tant que data scientist, je veux un dataset FR-EN de qualité | 3 | Critique | Dataset avec minimum 10k paires de phrases |
| US009 | En tant que data scientist, je veux analyser la fréquence des mots | 2 | Moyenne | Statistiques complètes sur les vocabulaires |
| US010 | En tant que data scientist, je veux visualiser les données | 3 | Moyenne | Histogrammes et nuages de mots |
| US011 | En tant que développeur, je veux un pipeline de preprocessing | 5 | Haute | Pipeline modulaire et réutilisable |
| US012 | En tant que développeur, je veux implémenter le preprocessing | 8 | Haute | Toutes les étapes fonctionnelles |
| US013 | En tant que développeur, je veux construire les vocabulaires | 3 | Haute | Vocabulaires FR et EN optimisés |
| US014 | En tant que développeur, je veux étudier le Word Embedding | 5 | Moyenne | Recommandation justifiée pour le projet |

### Epic 3: Développement des Modèles
**Valeur métier** : Modèles de traduction performants

| ID | User Story | Story Points | Priorité | Critères d'acceptation |
|----|------------|--------------|----------|------------------------|
| US015 | En tant que ML engineer, je veux comprendre et implémenter Seq2Seq | 8 | Critique | Architecture Seq2Seq fonctionnelle |
| US016 | En tant que ML engineer, je veux un prototype RNN basique | 5 | Haute | Modèle RNN simple qui fonctionne |
| US017 | En tant que ML engineer, je veux un prototype LSTM | 5 | Haute | Modèle LSTM optimisé |
| US018 | En tant que ML engineer, je veux un prototype GRU | 5 | Haute | Modèle GRU optimisé |
| US019 | En tant que data scientist, je veux comparer les performances | 3 | Haute | Graphiques d'accuracy et métriques |
| US020 | En tant que ML engineer, je veux optimiser le preprocessing | 5 | Moyenne | Pipeline amélioré basé sur les résultats |
| US021 | En tant que testeur, je veux valider les prédictions | 3 | Haute | Tests avec phrases réelles vs prédites |
| US022 | En tant que product owner, je veux sélectionner le meilleur modèle | 2 | Critique | Choix justifié du modèle final |

### Epic 4: Application et Déploiement
**Valeur métier** : Outil accessible aux utilisateurs finaux

| ID | User Story | Story Points | Priorité | Critères d'acceptation |
|----|------------|--------------|----------|------------------------|
| US023 | En tant que développeur web, je veux une API Flask | 8 | Critique | API REST fonctionnelle |
| US024 | En tant que utilisateur, je veux utiliser Hugging Face pour les cas non vus | 5 | Haute | Fallback avec transformers |
| US025 | En tant que testeur, je veux valider l'application | 3 | Haute | Tests d'intégration complets |
| US026 | En tant que devops, je veux déployer sur PythonAnywhere | 5 | Critique | Application accessible en ligne |
| US027 | En tant que utilisateur final, je veux utiliser l'outil en ligne | 2 | Critique | Interface fonctionnelle et intuitive |

### Epic 5: Documentation et Livraison
**Valeur métier** : Projet professionnel et reproductible

| ID | User Story | Story Points | Priorité | Critères d'acceptation |
|----|------------|--------------|----------|------------------------|
| US028 | En tant que développeur, je veux un notebook final propre | 5 | Haute | Notebook avec meilleur modèle uniquement |
| US029 | En tant que product owner, je veux un repository propre | 3 | Haute | Code organisé et documenté |
| US030 | En tant que présentateur, je veux des slides de qualité | 8 | Critique | Présentation complète et professionnelle |
| US031 | En tant que product owner, je veux une conclusion détaillée | 3 | Moyenne | Analyse des difficultés et apprentissages |
| US032 | En tant que démonstrateur, je veux préparer la demo | 2 | Haute | Démonstration fluide de l'outil |

---

## 📅 PLANIFICATION DES SPRINTS

### Sprint 1 (Semaines 1-2) : "Fondations"
**Objectif** : Poser les bases théoriques et acquérir les données

**Sprint Backlog** :
- US001, US002, US004, US005, US007 (Epic 1 - 19 points)
- US008, US009 (Epic 2 - 5 points)
- **Total** : 24 points

**Definition of Done** :
- ✅ Veille scientifique documentée et validée
- ✅ Dataset acquis et analysé
- ✅ Première analyse exploratoire réalisée

### Sprint 2 (Semaines 3-4) : "Préparation des Données"
**Objectif** : Préparer les données et développer les premiers prototypes

**Sprint Backlog** :
- US003, US006 (Epic 1 - 4 points)
- US010, US011, US012, US013, US014 (Epic 2 - 19 points)
- US015 (Epic 3 - 8 points)
- **Total** : 31 points

**Definition of Done** :
- ✅ Pipeline de préprocessing fonctionnel
- ✅ Vocabulaires construits
- ✅ Architecture Seq2Seq comprise et implémentée

### Sprint 3 (Semaines 5-6) : "Modélisation"
**Objectif** : Développer et comparer les modèles RNN

**Sprint Backlog** :
- US016, US017, US018, US019, US020, US021, US022 (Epic 3 - 28 points)
- **Total** : 28 points

**Definition of Done** :
- ✅ Trois prototypes fonctionnels (RNN, LSTM, GRU)
- ✅ Comparaison des performances réalisée
- ✅ Meilleur modèle sélectionné

### Sprint 4 (Semaines 7-8) : "Déploiement et Finalisation"
**Objectif** : Déployer l'application et finaliser le projet

**Sprint Backlog** :
- US023, US024, US025, US026, US027 (Epic 4 - 23 points)
- US028, US029, US030, US031, US032 (Epic 5 - 21 points)
- **Total** : 44 points

**Definition of Done** :
- ✅ Application Flask déployée et fonctionnelle
- ✅ Documentation complète
- ✅ Présentation finalisée
- ✅ Démonstration prête

---

## 📊 MÉTRIQUES ET SUIVI

### Vélocité estimée
- **Sprint 1** : 24 points (mise en route)
- **Sprint 2** : 31 points (montée en charge)
- **Sprint 3** : 28 points (focus technique)
- **Sprint 4** : 44 points (finalisation intensive)

### Indicateurs de suivi
- **Burndown Chart** : Suivi quotidien des story points restants
- **Velocity Chart** : Évolution de la vélocité par sprint
- **Cumulative Flow** : Répartition des tâches par statut

### Rituels Scrum
- **Daily Standup** : Quotidien (15 min max)
- **Sprint Planning** : Début de chaque sprint (2h)
- **Sprint Review** : Fin de chaque sprint (1h)
- **Sprint Retrospective** : Fin de chaque sprint (1h)

---

## 🔄 GESTION DES RISQUES

| Risque | Probabilité | Impact | Mitigation |
|--------|-------------|--------|------------|
| Dataset de mauvaise qualité | Moyenne | Haut | Validation précoce + datasets de backup |
| Complexité technique RNN | Haute | Haut | Veille approfondie + tutoriels pratiques |
| Problèmes de déploiement | Moyenne | Moyen | Tests précoces + documentation PythonAnywhere |
| Retard dans les sprints | Moyenne | Moyen | Buffer dans le sprint 4 + priorisation |

---

## 📋 DÉFINITION OF DONE GLOBALE

Une User Story est considérée comme terminée quand :
- ✅ Le code est écrit et testé
- ✅ La documentation est à jour
- ✅ Les tests passent
- ✅ Le code est intégré dans le repository
- ✅ La fonctionnalité est validée par l'équipe
- ✅ Les critères d'acceptation sont respectés

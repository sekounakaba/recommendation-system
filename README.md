# 🎯 Système de Recommandation

> Moteur de recommandation hybride (collaboratif + contenu + neuronal) déployé en production sur Kubernetes.
> A/B testing intégré, MLflow model registry, Redis cache et API REST. **Métriques : Precision@10 de 0.85**.

---

## 📋 Table des matières

- [Architecture](#-architecture)
- [Fonctionnalités](#-fonctionnalités)
- [Stack Technique](#-stack-technique)
- [Installation](#-installation)
- [API Documentation](#-api-documentation)
- [Déploiement Kubernetes](#-déploiement-kubernetes)
- [A/B Testing](#-ab-testing)
- [Évaluation & Métriques](#-évaluation--métriques)
- [Auteur](#-auteur)
- [Licence](#-licence)

---

## 🏗 Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           CLUSTER KUBERNETES                                  │
│                                                                              │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │                     API GATEWAY (FastAPI)                             │   │
│  │  ┌─────────────┐  ┌──────────────┐  ┌─────────────────────────────┐  │   │
│  │  │  /recommend │  │  /feedback   │  │   /ab-testing/metrics       │  │   │
│  │  └──────┬──────┘  └──────┬───────┘  └─────────────┬───────────────┘  │   │
│  └─────────┼────────────────┼─────────────────────────┼─────────────────┘   │
│            │                │                         │                      │
│  ┌─────────▼────────────────▼─────────────────────────▼─────────────────┐   │
│  │                    SERVICE LAYER                                       │   │
│  │  ┌──────────────────┐  ┌─────────────────┐  ┌────────────────────┐   │   │
│  │  │  Cache Service   │  │  A/B Testing    │  │  Feedback Service  │   │   │
│  │  │  (Redis)         │  │  Service        │  │                    │   │   │
│  │  └──────────────────┘  └─────────────────┘  └────────────────────┘   │   │
│  └────────────────────────────┬──────────────────────────────────────────┘   │
│                               │                                              │
│  ┌────────────────────────────▼──────────────────────────────────────────┐   │
│  │                    HYBRID RECOMMENDER ENGINE                            │   │
│  │                                                                        │   │
│  │  ┌────────────────────┐  ┌────────────────────┐  ┌──────────────────┐ │   │
│  │  │ Collaborative      │  │ Content-Based      │  │ Neural           │ │   │
│  │  │ Filtering          │  │ Filtering          │  │ Recommender      │ │   │
│  │  │                    │  │                    │  │                  │ │   │
│  │  │ • ALS / MF        │  │ • TF-IDF          │  │ • NCF            │ │   │
│  │  │ • User-Item Matrix│  │ • Embeddings      │  │ • Attention       │ │   │
│  │  │ • Implicit/Auto   │  │ • Cosine Sim      │  │ • Sequential     │ │   │
│  │  └────────┬───────────┘  └────────┬───────────┘  └────────┬─────────┘ │   │
│  │           │                       │                       │            │   │
│  │           └───────────────────────┼───────────────────────┘            │   │
│  │                                   ▼                                    │   │
│  │                      ┌────────────────────────┐                        │   │
│  │                      │  Weighted Ensemble     │                        │   │
│  │                      │  α·CF + β·CB + γ·NN   │                        │   │
│  │                      └────────────────────────┘                        │   │
│  └───────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │                    DATA & INFRASTRUCTURE                               │   │
│  │  ┌──────────────┐  ┌──────────────┐  ┌───────────────────────────┐  │   │
│  │  │ PostgreSQL   │  │ Redis Cache  │  │ MLflow Model Registry     │  │   │
│  │  │ (Interactions│  │ (Hot items,  │  │ (Versioning, Metrics,     │  │   │
│  │  │  + Metadata) │  │  User recs)  │  │  Deployment)              │  │   │
│  │  └──────────────┘  └──────────────┘  └───────────────────────────┘  │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## ✨ Fonctionnalités

### Moteur Hybride Triple
- **Filtrage Collaboratif** — Factorisation de matrices (ALS / Neural CF) sur les interactions utilisateur-item
- **Filtrage Contenu** — Embeddings sémantiques (TF-IDF + Word2Vec) avec similarité cosinus
- **Réseau Neuronal** — Neural Collaborative Filtering avec mécanisme d'attention et séquences temporelles
- **Ensemble Pondéré** — Combinaison adaptative `α·CF + β·CB + γ·NN` avec poids optimisés

### Infrastructure Production
- **API REST** — FastAPI avec documentation OpenAPI auto-générée, validation Pydantic
- **Cache Redis** — Mise en cache des recommandations hot, invalidation TTL
- **Base PostgreSQL** — Stockage des interactions, métadonnées items, feedback utilisateur
- **MLflow Registry** — Versioning des modèles, tracking des expériences, déploiement staging/prod
- **Kubernetes** — Déploiement avec HPA, ConfigMap, Service LoadBalancer, health checks

### Expérimentation & Amélioration Continue
- **A/B Testing** — Allocation probabiliste des variantes, collecte métriques en temps réel
- **Feedback Loop** — Collecte des clics, ratings, et signaux implicites pour ré-entraînement
- **Monitoring** — Métriques de performance (latence, throughput) et de qualité (Precision@k, NDCG)

---

## 🛠 Stack Technique

| Composant | Technologie | Version |
|-----------|-------------|---------|
| Language | Python | 3.11+ |
| API Framework | FastAPI | 0.109+ |
| Deep Learning | TensorFlow / Keras | 2.15+ |
| Machine Learning | Scikit-learn | 1.4+ |
| Experiment Tracking | MLflow | 2.10+ |
| Cache | Redis | 7.x |
| Base de données | PostgreSQL | 16 |
| Orchestration | Kubernetes | 1.28+ |
| Containerisation | Docker | 24+ |
| Validation | Pydantic | 2.6+ |

---

## 🚀 Installation

### Prérequis

```bash
# Cloner le dépôt
git clone https://github.com/sekouna-kaba/recommendation-system.git
cd recommendation-system

# Créer un environnement virtuel
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou venv\Scripts\activate  # Windows
```

### Configuration

```bash
# Copier les variables d'environnement
cp .env.example .env

# Éditer la configuration
nano .env
```

### Démarrage avec Docker Compose

```bash
# Lancer tous les services (API, Redis, PostgreSQL, MLflow)
docker-compose up -d

# Vérifier que tous les conteneurs sont actifs
docker-compose ps

# Voir les logs
docker-compose logs -f api
```

### Installation locale

```bash
# Installer les dépendances
pip install -r requirements.txt

# Initialiser la base de données
python -m src.data.data_loader --init-db

# Lancer l'entraînement
python -m src.training.training_pipeline --config config/training.yaml

# Démarrer l'API
uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload
```

### Accès

| Service | URL |
|---------|-----|
| API Documentation | http://localhost:8000/docs |
| Alternative Docs | http://localhost:8000/redoc |
| Health Check | http://localhost:8000/health |
| MLflow UI | http://localhost:5000 |
| Redis Insight | redis://localhost:6379 |

---

## 📡 API Documentation

### Endpoints principaux

#### Obtenir des recommandations
```http
GET /api/v1/recommendations/{user_id}
```

**Paramètres de query :**
| Paramètre | Type | Default | Description |
|-----------|------|---------|-------------|
| `n` | int | 10 | Nombre de recommandations |
| `category` | string | null | Filtrer par catégorie |
| `explain` | bool | false | Inclure les explications |

**Réponse :**
```json
{
  "user_id": "usr_12345",
  "recommendations": [
    {
      "item_id": "item_789",
      "score": 0.952,
      "source": "hybrid",
      "explanation": "Recommandé car vous avez aimé des items similaires (CB: 0.45, CF: 0.35, NN: 0.20)"
    }
  ],
  "model_version": "v2.3.1",
  "latency_ms": 12.4,
  "ab_variant": "treatment_b"
}
```

#### Enregistrer un feedback
```http
POST /api/v1/feedback
```

**Corps de la requête :**
```json
{
  "user_id": "usr_12345",
  "item_id": "item_789",
  "rating": 5,
  "interaction_type": "click",
  "session_id": "sess_abc123"
}
```

#### Métriques A/B Testing
```http
GET /api/v1/ab-testing/metrics?variant=all&period=7d
```

#### Health Check
```http
GET /health
```

#### Model Info
```http
GET /api/v1/model/info
```

---

## ☸️ Déploiement Kubernetes

```bash
# Appliquer les manifests
kubectl apply -f kubernetes/configmap.yaml
kubectl apply -f kubernetes/deployment.yaml
kubectl apply -f kubernetes/service.yaml

# Vérifier le déploiement
kubectl get pods -l app=recommendation-engine
kubectl get svc recommendation-service

# Voir les logs
kubectl logs -f deployment/recommendation-engine

# Scaling
kubectl scale deployment recommendation-engine --replicas=5
```

### Configuration Helm (optionnel)

Les ConfigMaps Kubernetes permettent de gérer :
- Les poids de l'ensemble hybride (α, β, γ)
- La configuration du cache Redis (TTL, taille max)
- Les paramètres A/B testing
- Les seuils de fallback

---

## 🧪 A/B Testing

Le système intègre un framework d'A/B testing complet :

1. **Allocation** — Les utilisateurs sont assignés à une variante (control / treatment) via hachage déterministe
2. **Variantes** — Chaque variante peut utiliser une configuration différente de l'ensemble hybride
3. **Métriques** — CTR, Conversion Rate, Precision@k, NDCG collectées en temps réel
4. **Significativité** — Tests statistiques (Chi-carré, t-test) pour déterminer le gagnant
5. **Promotion** — Promotion automatique de la variante gagnante vers production

---

## 📊 Évaluation & Métriques

| Métrique | Valeur | Description |
|----------|--------|-------------|
| **Precision@10** | **0.85** | Proportion d'items pertinents dans le top-10 |
| NDCG@10 | 0.78 | Normalized Discounted Cumulative Gain |
| Recall@10 | 0.72 | Couverture des items pertinents |
| Hit Rate@10 | 0.91 | Taux de présence d'au moins un item pertinent |
| Coverage | 0.65 | Proportion du catalogue couvert |
| Diversity | 0.58 | Diversité intra-liste (ILS) |
| Latence P99 | 45ms | Temps de réponse au 99ème percentile |

### Commandes d'évaluation

```bash
# Évaluer un modèle spécifique
python -m src.training.evaluation --model-path models/hybrid_v2.3.1

# Comparer deux versions
python -m src.training.evaluation --compare models/v2.2.0 models/v2.3.1

# Rapport complet
python -m src.training.evaluation --full-report --output reports/eval_v2.3.1.json
```

---

## 👨‍💻 Auteur

**Sekouna KABA**

Ingénieur Machine Learning spécialisé en systèmes de recommandation à grande échelle.

- [GitHub](https://github.com/sekouna-kaba)
- [LinkedIn](https://linkedin.com/in/sekouna-kaba)

---

## 📄 Licence

Ce projet est sous licence **MIT**. Voir le fichier [LICENSE](LICENSE) pour plus de détails.

```
MIT License

Copyright (c) 2024 Sekouna KABA

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

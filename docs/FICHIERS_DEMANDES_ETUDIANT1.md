# Fichiers demandés à l'étudiant 1 (WELFake + FakeNewsNet combinés)

**De :** Étudiant 2 (modèle eHCAN)
**À :** Étudiant 1 (données)
**Objet :** les fichiers nécessaires pour ré-entraîner eHCAN sur les données combinées et corriger le
*shortcut learning* (voir `docs/PLAN_ACTION.md`).

---

## 1. Données découpées (indispensables)

Dossier : `data/processed_v3/`

| Fichier | Contenu |
|---|---|
| `train.csv` | Articles d'entraînement |
| `val.csv` | Articles de validation (sélection du modèle) |
| `test.csv` | Articles de test (ouvert une seule fois) |

**Colonnes obligatoires dans chaque CSV :**

| Colonne | Description |
|---|---|
| `article_id` | Identifiant unique, **préfixé par le dataset** (ex. `welfake_123`, `fnn_pf_456`) pour éviter les collisions |
| `title` | Titre nettoyé |
| `text` | Corps de l'article nettoyé |
| `label` | `0 = REAL`, `1 = FAKE` (même convention partout, **vérifier FakeNewsNet**) |
| `dataset` | `welfake` / `politifact` / `gossipcop` |
| `source` | Site ou domaine d'origine (ex. `reuters.com`, `breitbart.com`). Mettre `unknown` si inconnu |
| `label_type` | `source_level` (WELFake) ou `fact_checked` (FakeNewsNet) |
| `n_words` | Nombre de mots après nettoyage |
| `body_hash` | Hash du texte (détection des doublons exacts) |
| `group_id` | Groupe de doublons / quasi-doublons (titre + MinHash) |
| `near_group_id` | Composante de quasi-doublons (Jaccard ≥ 0,8) |

**Règles de découpage à respecter :**
- Aucun groupe (`group_id`) ni quasi-doublon partagé entre train, val et test, **y compris entre
  WELFake et FakeNewsNet**, car certains articles existent dans les deux.
- Si possible, **découpage par source** : un même site ne doit pas apparaître à la fois dans le train
  et dans le test.
- Garder une proportion REAL/FAKE indiquée pour chaque split et chaque dataset.

---

## 2. Jeux de test externes séparés (indispensables)

Dossier : `data/processed_v3/external/`

| Fichier | Contenu |
|---|---|
| `test_politifact.csv` | Test PolitiFact seul, mêmes colonnes que ci-dessus |
| `test_gossipcop.csv` | Test GossipCop seul, mêmes colonnes |
| `test_welfake.csv` | Test WELFake seul, mêmes colonnes |

Ces fichiers servent à mesurer la **généralisation par dataset**. Ils peuvent être des sous-ensembles
de `test.csv` filtrés par la colonne `dataset`.

---

## 3. Fichiers bruts et scripts (indispensables pour reproduire)

| Fichier | Pourquoi |
|---|---|
| `data/raw/WELFake_Dataset.csv` | CSV original de WELFake |
| `data/raw/politifact_fake.csv`, `politifact_real.csv` | FakeNewsNet PolitiFact original (avec `news_url`) |
| `data/raw/gossipcop_fake.csv`, `gossipcop_real.csv` | FakeNewsNet GossipCop original (avec `news_url`) |
| `ehcan/preprocessing_v3.py` | Nouveau nettoyage (le même pour l'entraînement **et** pour `predict.py`) |
| `scripts/merge_datasets.py` | Script de fusion WELFake + FakeNewsNet |
| `requirements-lock.txt` | Versions exactes des bibliothèques |

> Si FakeNewsNet ne fournit que des URLs (pas le texte), préciser **comment le texte a été récupéré**
> et combien d'articles ont été perdus (liens morts).

---

## 4. Artefacts pour le modèle (indispensables)

Dossier : `artifacts_v3/`, recalculés **uniquement sur le train combiné**

| Fichier | Contenu |
|---|---|
| `vocab.json` | Vocabulaire (40 000 mots) |
| `embedding_matrix.npy` | Matrice GloVe 100d alignée sur le vocabulaire |
| `scaler.joblib` | Normaliseur des features de style |
| `feature_names.json` | Noms des 13 features |
| `config.json` | `max_sents`, `max_words`, `label_map`, version du prétraitement… |

Dossier : `tensors_v3/` (trop lourd pour GitHub : Google Drive ou dataset Kaggle)

| Fichier | Contenu |
|---|---|
| `train_*.npy` / `val_*.npy` / `test_*.npy` | Tenseurs mots (48 × 50), features, labels |
| `external_*.npy` | Tenseurs des tests PolitiFact, GossipCop et WELFake séparés |

---

## 5. Rapports d'audit (importants pour la présentation)

| Fichier | Contenu |
|---|---|
| `audit_v3.json` | Nombre d'articles par étape, par dataset et par label ; doublons supprimés |
| `removed_articles.csv` | Articles supprimés, avec la raison |
| `near_duplicate_edges.csv` | Paires de quasi-doublons trouvées |
| `source_markers.csv` | Fréquence des marqueurs de source par label **avant et après** nettoyage (`(Reuters)`, `via :`, `watch ... below`, `read more at`, datelines…) |
| `source_distribution.csv` | Nombre d'articles REAL/FAKE **par source et par dataset** |
| `baseline_tfidf_lr.json` | Scores TF-IDF + LR sur val/test **et** sur chaque test externe |

---

## Résumé : le minimum pour démarrer

1. `data/processed_v3/train.csv`, `val.csv`, `test.csv` (avec les colonnes **`dataset`** et **`source`**)
2. `data/processed_v3/external/test_politifact.csv`, `test_gossipcop.csv`, `test_welfake.csv`
3. `artifacts_v3/` (vocab, embeddings, scaler, config)
4. `ehcan/preprocessing_v3.py`

Le reste (tenseurs, audits, bruts) peut suivre, mais il est nécessaire pour la reproductibilité et le rapport.

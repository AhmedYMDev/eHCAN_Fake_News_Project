# Plan d'action : supprimer le raccourci (shortcut learning) d'eHCAN

## Rappel du problème

eHCAN atteint **~99 %** sur WELFake, mais ce score est **gonflé**. Le modèle n'a pas appris à
distinguer le vrai du faux : il a appris à **reconnaître le site d'origine** de l'article.

- Articles **REAL** : surtout Reuters → « (Reuters) », « WASHINGTON - », « u.s. », style d'agence.
- Articles **FAKE** : sites partisans → « via : breitbart news », « watch the segment below »,
  « read more at wnd », « submit your review ».

**Preuves :**
1. L'attention d'eHCAN se concentre sur ces phrases sans contenu (`results/attention_examples.txt`).
2. Un simple TF-IDF + LR atteint déjà 94,6 %, donc le label est lisible dans le vocabulaire.
3. 99 %, c'est trop : la littérature rapporte plutôt 70–80 % pour BERT sur des données propres.
4. Le test vient de la même source (WELFake), avec les mêmes indices. Le problème ne pouvait donc pas apparaître.

**Cause :** les labels de WELFake sont attribués **par site** (*source-level labels*), pas
article par article. Le défaut vient des données, pas du modèle.

---

## Vue d'ensemble

| # | Étape | Où | Durée estimée |
|---|---|---|---|
| 0 | Enregistrer la baseline actuelle | CPU | 10 min |
| 1 | Audit : identifier les indices de source | CPU | 1–2 h |
| 2 | Nettoyage V3 et contrôle | CPU | 2–3 h |
| 3 | Préparer un test externe (PolitiFact / GossipCop) | CPU | 1 h |
| 4 | Ré-entraîner eHCAN sur les données V3 | Kaggle GPU | 2–4 h |
| 5 | Comparer et interpréter | CPU | 1–2 h |
| 6 | Mettre à jour GitHub, `predict.py` et le rapport | — | 1 h |

---

## Étape 0 : Enregistrer la baseline

**Pourquoi :** pour pouvoir comparer avant et après.

**Actions :**
- Conserver les chiffres actuels : eHCAN test macro-F1 **0,9895**, TF-IDF + LR **0,9462**.
- Garder `results/attention_examples.txt` comme exemple « avant ».

**Résultat attendu :** une référence « avant » claire.

---

## Étape 1 : Audit, ou trouver tous les indices de source

**Pourquoi :** on ne peut pas supprimer un indice qu'on n'a pas identifié.

**Actions :**
- Entraîner TF-IDF + LR sur WELFake V2 et extraire les **50 n-grammes les plus pondérés**
  pour chaque classe.
- Y ajouter les motifs déjà vus dans l'attention : `via :`, `watch ... below`, `read more at`,
  `submit your review`, `(Reuters)`, datelines du type `WASHINGTON -`, `u.s.`.
- Mesurer la **fréquence de chaque motif par classe** (% REAL vs % FAKE).

**Résultat attendu :** un tableau de motifs avec leurs fréquences, par exemple
*« (Reuters) » : 70 % des REAL / 0,1 % des FAKE*. C'est une preuve directe pour la présentation.

---

## Étape 2 : Nettoyage V3

**Pourquoi :** retirer le raccourci pour obliger le modèle à lire le contenu.

**Actions :**
- Ajouter les motifs de l'étape 1 dans un nouveau `ehcan/preprocessing_v3.py`
  (en conservant V2 intact).
- **Règle essentielle :** appliquer les mêmes règles aux deux classes. Le label ne doit
  jamais servir à choisir quoi nettoyer.
- Refaire l'audit : ré-entraîner TF-IDF + LR sur les données V3 et ré-examiner les poids.

**Résultat attendu :**
- TF-IDF + LR **baisse** (par exemple de 94 % à ~85 %), ce qui confirme que ces motifs portaient le label.
- Si le score reste à ~94 %, il reste des indices à trouver : on revient à l'étape 1.

---

## Étape 3 : Test externe (PolitiFact / GossipCop)

**Pourquoi :** c'est le vrai test de généralisation. Les articles viennent d'autres sites et leurs labels
viennent de **fact-checkers**, pas du site.

**Jeux de données identifiés sur Hugging Face :**

| Dataset | Origine du label | Remarque |
|---|---|---|
| `LittleFish-Coder/Fake_News_PolitiFact` | Fact-checkers PolitiFact | Politique, proche de WELFake |
| `LittleFish-Coder/Fake_News_GossipCop` | Fact-checkers GossipCop | Plus grand, mais sujets people |
| `Ahren09/FakeNewsNet` | PolitiFact + GossipCop | Les deux réunis |

**Actions :**
- Télécharger, vérifier les colonnes (texte, label) et le nombre d'exemples.
- **Aligner les labels** sur la convention du projet : `0 = REAL`, `1 = FAKE`.
- Appliquer exactement le même prétraitement (V3) que pour l'entraînement.
- Vérifier qu'il n'y a pas de doublons avec WELFake.

**Résultat attendu :** un ou deux jeux de test que le modèle n'a **jamais** vus.

---

## Étape 4 : Ré-entraîner eHCAN (Kaggle, GPU)

**Pourquoi :** apprendre à partir du contenu, pas de la source.

**Actions :**
- Reconstruire les tenseurs avec V3 (`ehcan/build_inputs_v2.py` adapté).
- Reprendre `notebooks/ehcan_training.ipynb` avec **les mêmes hyper-paramètres et les mêmes
  seeds** (42, 43, 44) pour une comparaison équitable.
- *(Optionnel)* Si la source de chaque article est récupérable, faire un **split par site** :
  aucun site du test ne doit apparaître dans le train.

**Résultat attendu :** un nouveau checkpoint `checkpoints/ehcan_v3.pt`.

---

## Étape 5 : Comparer et interpréter

**Tableau final :**

| Modèle | WELFake test | PolitiFact | GossipCop |
|---|---|---|---|
| eHCAN V2 (actuel) | ~99 % | ? (chute attendue) | ? |
| eHCAN V3 (nettoyé) | plus bas (~90 % ?) | meilleur | meilleur |
| TF-IDF + LR V3 | … | … | … |

**Actions :**
- Régénérer les exemples d'attention : le modèle doit maintenant regarder des phrases
  **informatives**, pas « via : breitbart news ».
- Présenter le résultat honnêtement : un score plus bas, mais **fiable**.

---

## Étape 6 : GitHub, application et rapport

- Committer sur la branche de travail : `preprocessing_v3.py`, scripts d'audit, nouveaux résultats.
- Mettre à jour `README.md` avec une section **« Shortcut learning : diagnostic et correction »**.
- Mettre à jour `predict.py` (utilisé par l'application de l'étudiant 3) pour qu'il applique **V3**.
  L'inférence doit rester identique à l'entraînement.

---

## Vocabulaire pour la présentation

| Terme | Signification |
|---|---|
| **Shortcut learning** | Le modèle apprend un raccourci facile au lieu de la vraie tâche |
| **Source bias / dataset bias** | Les données contiennent des indices de la source qui révèlent le label |
| **Data leakage** | Une information liée au label « fuit » dans l'entrée (ex. « via : breitbart ») |
| **Generalization** | Capacité du modèle à fonctionner sur des données jamais vues |
| **Source-level labels** | Label attribué selon le site, pas selon chaque article |

---

## En une phrase

**Identifier les indices (1) → les supprimer (2) → préparer un test externe (3) → ré-entraîner (4)
→ comparer (5) → publier (6).**
Un score plus bas mais honnête vaut mieux qu'un 99 % qui ne généralise pas.

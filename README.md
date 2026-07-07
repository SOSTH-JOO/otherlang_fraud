# Détection de fraude textuelle — Système hybride ML + Règles expertes

Détection de fraude dans les réponses textuelles soumises par les utilisateurs d'une application web/mobile d'apprentissage de langues, à partir d'un système hybride combinant un modèle de Machine Learning et un moteur de règles métier.

## Architecture

```
Réponse utilisateur (sentenceNLP brut)
                │
                ▼
   Extraction des facteurs (is_generic, english, short_message)
                │
      ┌─────────┴─────────┐
      ▼                   ▼
Machine Learning     Règles expertes
 (poids 80%)             (poids 20%)
      └─────────┬─────────┘
                ▼
         Score final
   Fraude si score ≥ 75
```

- **is_generic** : similarité sémantique (SentenceTransformer `all-MiniLM-L6-v2`, seuil cosinus 0.82) avec une liste de phrases génériques de référence (salutations, formules passe-partout...).
- **english** : détection de langue (`langdetect`) — 1 si anglais, 0 sinon (toute réponse non anglaise est considérée comme suspecte).
- **short_message** (règle experte) : 1 si la réponse contient moins de 4 mots.

## Structure du dépôt

```
.
├── api.py                      # API FastAPI de prédiction
├── training.py              # Pipeline complet : prétraitement, nettoyage, entraînement, évaluation
├── prediction.py            # Pipeline de prédiction sur nouvelles données + export Excel
├── EXEMPLES DE LIEN.txt     # Exemples de requêtes prêtes à coller dans le navigateur
├── requirements.txt
├── utils/
│   ├── generic.py              # is_generic_semantic() + embeddings de référence (SentenceTransformer)
│   └── clean_json.py           # fonctions utilitaires (parsing JSON, règles, fusion) — dupliquées avec api.py
├── models/
│   ├── fraud_detection.pkl     # modèle LogisticRegression entraîné
│   ├── fraud_cols.pkl          # liste des colonnes/features utilisées à l'entraînement
│   ├── sentence_modl.pkl       # SentenceTransformer (all-MiniLM-L6-v2) sérialisé
│   └── sentence_detection.pkl  # non référencé par le code actuel
└── data/
    ├── export_raw_test.csv     # échantillon brut utilisé 
    ├── export_annoted.csv      # dataset annoté manuellement (colonne is_fraud), utilisé pour l'entraînement
    └── resultats_preciction.xlsx  # sortie de prédiction
```

## ETAPE 1 : Installation de l'environnement et des packages

```bash
python -m venv .venv
source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Données sources

Chaque message brut provient d'un export contenant un champ `sentenceNLP` (sortie Stanford CoreNLP), dont le texte brut (`raw_text`) est extrait par tokenisation. Colonnes attendues : `id, customerId, chatType, chatId, messageId, userId, wordCount, lessonCount, errorCount, result, sentenceNLP, createdAt, edition`.

## Pipeline

### ETAPE 2: Entraînement — `training.py`
```bash
python training.py
```
1. **Prétraitement** : parsing de `data/export_raw_test.csv`, extraction du texte brut depuis `sentenceNLP`, filtrage des lignes au format JSON invalide.
2. **Nettoyage** : suppression des doublons, des espaces superflus et des retours à la ligne.
3. **Préparation** : calcul de `is_generic`, `english`, `short_message`, `nb_word`.
4. **Annotation manuelle obligatoire** : la colonne `is_fraud` doit être annotée à la main avant l'entraînement (un fichier déjà annoté est fourni en exemple : `data/export_annoted.csv`).
5. **Entraînement** d'une régression logistique (`LogisticRegression`) sur les facteurs `is_generic` et `english`.
6. **Évaluation** (résultats obtenus sur le jeu de test, 20%) : Accuracy 0.97, Precision 1.00, Recall 0.87.
7. **Sauvegarde** : `models/fraud_detection.pkl` (modèle) et `models/fraud_cols.pkl` (colonnes utilisées).

### ETAPE 3 : Prédiction — `prediction.py`

```bash
python prediction.py
```

1. Même prétraitement/nettoyage que pour l'entraînement, sur de nouvelles données.
2. Calcul de `ml_proba` (probabilité de fraude du modèle ML, mise à l'échelle sur 100) et `rule_score` (+20 si message court).
3. Fusion des scores : `score_final = 0.8 × ml_proba + 0.2 × rule_score` → fraude si `score_final ≥ 75`.
4. Export du résultat annoté dans `data/resultats_preciction.xlsx`.

### ETAPE 4: API — `api.py`

**Lancement du serveur :**
```bash
uvicorn api:app --reload

```

Service FastAPI exposant :

| Endpoint | Méthode | Description |
|---|---|---|
| `/prediction/{item}` | GET | Prend en entrée une ligne brute au format export CSV (contenant `sentenceNLP`), retourne `is_fraud`, `raw_text` et `code` |



**Test via navigateur (lien direct) :**

Coller un des liens de `EXEMPLES DE LIEN.txt` dans la barre d'adresse. Exemple de réponse attendue :

```json
{
    "is_fraud": 0,
    "raw_text": "I  think  that  the  most  efficient  solution  is  offering  free  helmet,  this  problem  disappears.",
    "code": 200
}
```

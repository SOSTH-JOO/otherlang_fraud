import numpy as np
import pandas as pd
import re
import json
import seaborn as sns
from langdetect import detect
#from utils.generic import is_generic_semantic, ref_embeddings, model
import matplotlib.pyplot as plt
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer # les similarité
from sklearn.decomposition import TruncatedSVD    # reduction de dimension
from sklearn.ensemble import IsolationForest         # algorithme de classification
from sklearn.linear_model import LogisticRegression  # algorithme de classification
from sklearn.metrics import classification_report  # afficher les performance de l' entrainement
from sklearn.model_selection import train_test_split  # separer les donnée ( 80% pour entrainement et 20% pour evaluation oubien test)


from langdetect import detect
from langdetect.lang_detect_exception import LangDetectException

from utils.generic import is_generic_semantic, ref_embeddings, model


from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report
)

# identification de la langue parlé dans le texte
def safe_detect(text):
    try:
        return 1 if detect(text) =="en" else 0
    except LangDetectException:
        return 0  # error => no english
def extract_raw_text(text_nlp):
    sentence_dict = json.loads(text_nlp)  # conversion en dictionnaire
    #sentence_list = sentence_dict["sentences"]
    text = ""
    for elt in sentence_dict["sentences"]:
        token = elt["tokens"]
        #print(token)
        for tok in token:
            text += tok.get("before","")
            text += tok.get("originalText","")
            text += tok.get("after","")
    return text


sp2='}]}]}",'
sp1='"{'
rows = []


with open("data/export_raw_test.csv", "r", encoding="utf-8" ) as file:

    header = file.readline().lower().strip("\n").split(",")
    next(file) 

    for l in file:
    #print(l)
        
        f_split = l.split(sp1)
        first_part = f_split[0].strip(",")

        s_split = f_split[1].split(sp2)
        #print(len(s_split) )

        if len(s_split) ==2:
            last_2 = s_split[1]  # date + edition
        else:
            pass

        nlp_text = sp1+  s_split[0] + sp2  # nlp
        new_nlp = nlp_text.replace('"', '"')

        #print(f_split)
        new_nlp = new_nlp.strip(',')
        new_nlp = new_nlp.strip('"')
        #print(first_part )

        row = first_part.split(",") + [new_nlp] + last_2.strip("\n").split(',') 
        # row = first_part.split(",") + ['"'+new_nlp+'"'] + last_2.strip("\n").split(',') 
        rows.append(row)

#  On crée un nouveau dataset
df = pd.DataFrame(rows, columns=header)
# Filtre : on retire les mauvais format json du fichier

def checkjson(string_data):   
    try:
        json.loads(string_data)
        return True
    except json.JSONDecodeError:
        return False

df = df[ df["sentencenlp"].apply(checkjson) ]
# On crée une nouvelle colonne raw_text
df["raw_text"] = df["sentencenlp"].apply(extract_raw_text)
# on crée une colonne is_fraud
df["is_fraud"] = 0
# <p style="text-align: center;">
# Supprime les doublons
df = df.drop_duplicates()
# Suppression des lignes qui ont des doublons dans la colonne raw_text
df = df.drop_duplicates(["raw_text"])
# Suppression des espaces autours de raw_text
df["raw_text"] = df["raw_text"].str.strip()
# Suppression des retours a la ligne par le vide dans raw_text
df["raw_text"] = df["raw_text"].apply(lambda text: re.sub(r'\n', " ", text))
# Reiniitialiser le compteur des indexes 
df = df.reset_index(drop=True)
# Calcul le nombre total de mots saisies
df["nb_word"] = df["raw_text"].apply(lambda text: len(re.split(r'\s+',text))  )
# conversion de la colonne createdat au format date
df["createdat"] = df["createdat"].apply( lambda dte: dte.strip('"'))  # enlever les doubles guilletmets autours
df["createdat"] = pd.to_datetime(df["createdat"], errors="coerce")
#Identification des phrases generique dans raw_text 
# La fonction astype(int) remplace True par  1 = generic  et False par 0 = non generic
df["is_generic"] = df["raw_text"].apply(lambda text: is_generic_semantic(text, ref_embeddings, model)  ).astype(int)
# Ajouter une nouvelle colonne type pour flager les type de fraude
df["type"]=""
# Identification de la langue parlé dans raw_text   
df["english"] = df["raw_text"].apply(lambda text: safe_detect(text) )
# Règle 1 de longueur relative aux réponses trop courtes. Nombre de mots inférieurs à 4.
df["short_message"] = df["raw_text"].apply(lambda text: 1 if len(re.split(r'\s+',text)) < 4 else 0  )
# reorganisons l' ordre des colonnes afin de place la colonne is fraud en derniere position
new_order = ['id', 'customerid', 'chattype', 'chatid', 'messageid','userid', 'wordcount', 'lessoncount', 'errorcount', 'result',
       'sentencenlp', 'createdat', 'edition', 'raw_text', 
       'nb_word', 'is_generic', 'short_message', 'english', 'type', 'is_fraud']

df = df[new_order]
df.shape
# ce dataset est issue du dataset pretraitée
df_annoted = pd.read_csv("data/export_annoted.csv")
df_annoted.head(3)
#Histogramme de la variable is_generic
df_annoted["is_generic"].hist()
#Histogramme de la variable type
df_annoted["type"].hist()
#Histogramme de la variable is_fraud
df_annoted["is_fraud"].hist()
"""
                 Données de la réponse
                         │
                         ▼
               Extraction des variables (facteurs)
                         │
        ┌────────────────┴────────────────┐
        ▼                                 ▼
Machine Learning                 Moteur de règles
 (probabilité poids = 80%)                    (score métier poids = 20%)
        │                                 │
        └────────────────┬────────────────┘
                         ▼
                  Fusion des scores
                         ▼
                Décision finale

"""
# Choix des variables
X = df_annoted[["is_generic","english"]]

y = df_annoted["is_fraud"]
# Separation des données
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
# Choix de l' algorithme d' apprentissage : LogisticRegression
log_model = LogisticRegression(max_iter=10000)

# lancer l' entrainement du model
log_model.fit(X_train, y_train)
# tester le modele
y_pred_log = log_model.predict(X_test)
# tester le modele
y_pred_log = log_model.predict(X_test)
# PRECISION : Fiabilité des predictions classées Fraude   ( 0 - 1 )
precision = precision_score(y_test, y_pred_log)

print("\n")
print("============ PRECISION ================")
print("Precision :", precision)
print("============ PRECISION ================")
print("\n")
# RECALL:  Capacité à détecter toutes les non fraudes
recall = recall_score(y_test, y_pred_log)

print("\n")
print("============ RECALL ================")
print("Recall :", recall )
print("============ RECALL ================")
print("\n")
#MATRICE DE CONFUSION
cm = confusion_matrix(y_test, y_pred_log)

print("============ MATRICE DE CONFUSION ================")
print(cm)
print("============ MATRICE DE CONFUSION ================")
print("\n")
# HEAPMAP MATRICE
sns.heatmap(cm, annot=True, fmt="d")

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()
#=============================================================
#============ INTERPRETATION CONFUSION MATRICE =================================
# Le modele  predit correctement    926    cas non fraudes (True  Negative)
# Le modele a predis correctement    263    cas  fraude  (True Positive)
# Le modele se trompe sur  0  cas jugés fraude (False Positive)
# Le modele se trompe sur 41 cas jugés non fraude  alors qu' en realité ce sont des fraudes (False Negative)
# REPORT
print("============ REPORT ================")
print(classification_report(y_test, y_pred_log))
print("============ REPORT  ================")
print("\n")
df["short_message"]
# ============================
# SAUVEGARDE  DU MODEL
# ============================

# sauvegarde du modele
joblib.dump(log_model, 'models/fraud_detection.pkl')

# sauvegarde des colonnes
joblib.dump(X.columns.tolist(), "models/fraud_cols.pkl")
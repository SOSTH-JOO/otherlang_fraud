import numpy as np
import pandas as pd
import re
import json
import seaborn as sns
from langdetect import detect
from utils.generic import is_generic_semantic, ref_embeddings, model
import matplotlib.pyplot as plt

from joblib import load as jload

# charger le modele entrainé
ml_model = jload("models/fraud_detection.pkl")

facteurs  = jload("models/fraud_cols.pkl")

from langdetect import detect
from langdetect.lang_detect_exception import LangDetectException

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

#Identification des phrases generique dans raw_text 
# La fonction astype(int) remplace True par  1 = generic  et False par 0 = non generic
df["is_generic"] = df["raw_text"].apply(lambda text: is_generic_semantic(text, ref_embeddings, model)  ).astype(int)

# Identification de la langue parlé dans raw_text   
df["english"] = df["raw_text"].apply(lambda text: safe_detect(text) )

# Règle 1 de longueur relative aux réponses trop courtes. Nombre de mots inférieurs à 4.
df["short_message"] = df["raw_text"].apply(lambda text: 1 if len(re.split(r'\s+',text)) < 4 else 0  )
#df.head(5)

# On crée un nouveau dataset composée des facteurs choisi
df_X = df.copy()[ ['is_generic', 'english'] ] 
#df_X.shape
#df_X.head(3)


# desactive les notifications
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# On ajoute une colonne ml_proba pour stocker les probabilités de fraude de chaque du dataset df_X . Par defaut elle prend la valeur 0
df_X["ml_proba"] = 0.0

#df_X.head(2)

# Calcul de la probabilités de fraude . Après on multiplie par 100 pour convertir la probabilité en une valeur sur une echelle de 100  
for index ,  row in df_X.iterrows():

    # ici df_X.iat[items, 2] est la colonne ml_proba
    df_X.iat[index, 2] = ml_model.predict_proba( [ [row["is_generic"] , row["english"]] ] )[0][1] * 100
#df_X.head(5)

# supprimons dabord les deux facteurs du dataframe principale df pour eviter les doublons de colonnes lors de la combinaison . 
df = df.drop(columns=['is_generic', 'english'])


# combinaison des deux dataframe  df_X et df sur l' axe horizontal
new_df = pd.concat([df, df_X], axis=1 )

#df = df.reset_index(drop=True)
# initialisons la colonne rule_score pour enregistrer les scores regles expertes
new_df["rule_score"] = 0


# Cette fonction calcul le score des regles expertes 
# Nous accordons un score de 20  à toutes reponse courtes
def compute_rule_score( serial):
    
    score = 0
    if serial["short_message"] == 1:
        score+=20
    
    return score


# Cacul du score total par enregistrements
# la colonne rule_score a l' indexe 20
for  index , serie in  new_df.iterrows():

    # ici new_df.iat[index, 20] est la colonne rule_score
    new_df.iat[index, 20] = compute_rule_score( serie)
    
#new_df.head(3)


# Fonction calculant le score final des systemes ML + regles expertes 
# Ici nous avons accordé un poids de 80% au ML et 20% aux regles expertes
def fusion_prediction(ml_proba, rule_score):
    
    final_score = (0.8 * ml_proba ) + (0.2 * rule_score)
    
    if final_score >= 75 :
        return 1
    else :
        return 0
#new_df.columns
# fusion prediction machine + score regles

# la colonne is_fraud a l' indexe 14
for  index , serie in  new_df.iterrows():

    # ici new_df.iat[index, 14] est la colonne rule_score
    new_df.iat[index, 14] = fusion_prediction(serie["ml_proba"], serie["rule_score"])
#new_df.head(5)


# reorganisons l' ordre des colonnes
new_order = ['id', 'customerid', 'chattype', 'chatid', 'messageid','userid', 'wordcount', 'lessoncount', 'errorcount', 'result',
       'sentencenlp', 'createdat', 'edition', 'raw_text', 
       'nb_word', 'is_generic', 'short_message', 'english','rule_score','ml_proba', 'is_fraud']

new_df = new_df[new_order]
#new_df.tail(3)


# On crée la colonne resultat_fraud . Si is_fraud = 1 alors resultat_fraud = Fraude sinon Non Fraude
new_df["resultat_fraud"] = new_df["is_fraud"].apply(lambda val: "Fraude" if val ==1 else "Non Fraude" )
#new_df.head(5)


# selection des colonne à exporter
df_resultat = new_df[ ['id', 'customerid', 'chattype', 'chatid', 'messageid','userid', 'wordcount', 'lessoncount', 'errorcount', 'result',
       'sentencenlp', 'createdat', 'edition', 'raw_text', 'is_fraud', 'resultat_fraud']]

# exportons au format excel
df_resultat.to_excel("data/resultats_prediction.xlsx")
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from joblib import load as jload
from langdetect import detect
from langdetect.lang_detect_exception import LangDetectException
import re
from utils.generic import is_generic_semantic, ref_embeddings #,model

from joblib import load as jload

# charger le modele entrainé
sentce = jload("models/sentence_modl.pkl")

# charger le modele entrainé
ml_model = jload("models/fraud_detection.pkl")

# initier le serveur web
app = FastAPI()

rows = []


import json

def checkjson(string_data):   
    try:
        json.loads(string_data)
        return True
    except json.JSONDecodeError:
        return False
    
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

   

###A supprimer ....to_delete
def predict_fusion(rule_score,  **factor):
    
    poids_ml    = 80   # Ce poids accorde plus d' importance à la prediction du modele ML
    poids_regle = 20  # Ce poids 

    print("#============ PREDICTION ML ===============================================")
    # Preparation des facteurs à fournir au modele en vue de predire
    X = [list(factor.values())]

    #la methode predict_proba  renvoi la probabilité d'appartenance à chaque classe ( classe non fraude et classe  fraude) 
    prediction_prob = ml_model.predict_proba(X)  # [[0.5 ,0.9]]


    # Extraction de la probibalité Fraude ( classe 1)
    probabilte_fraude = prediction_prob[0][1]
    print( "Probabilité fraude", probabilte_fraude)   # ramene un nombre entre 0 et 1

    #### score Machine Learning (ml) : 
    # On multiplie par 100 uniquement pour transformer la probabilité en une valeur sur une echelle de 100, ce qui facilite des operations avec les valeurs  du moteur de règles.
    ml_score = probabilte_fraude * 100   
   
    print("#============ REGLES EXPERTES ===============================================")
    regle_score = rule_score

    final_score = (0.8 * ml_score) + (0.2 * regle_score)
    print("Final score", final_score)

    if final_score >= 75 :
        return "😡 Le Texte est faux"
    else :
        return "- 👋🏿 Le Texte est normal"


# met tous les  element de chaque ligne du fichier brut dans une liste . format sentencenlp au bon format
def build_row(raw_row):

    sp2='}]}]}",'
    sp1='"{'
    

    f_split = raw_row.split(sp1)  # devise en deux parties la ligne : une partie de id à resultat et 2e partie de sentencenlp jusqu' a la fin
    first_part = f_split[0].strip(",") #  on selectionne la premiere partie compos" des colonnes : 'id', 'customerid', 'chattype', 'chatid', 'messageid','userid', 'wordcount', 'lessoncount', 'errorcount', 'result'

    s_split = f_split[1].split(sp2)  # on selectionne la deuxieme partie apartir de sentencenlp et ensuite divison en deux : une partie pour sentencenlp et l' autres les deux derniere colonnes
    #print(len(s_split) )

    if len(s_split) == 2:
        last_2 = s_split[1]  # les deux dernieres colonnes date + edition
    else:
        pass

    nlp_text = sp1+  s_split[0] + sp2  # oon reconstruit la colonne sentencenlp
    new_nlp = nlp_text.replace('"', '"')

    #print(f_split)
    new_nlp = new_nlp.strip(',')
    new_nlp = new_nlp.strip('"')
    #print(first_part )

    row = first_part.split(",") + [new_nlp] + last_2.strip("\n").split(',') 
    return row



def fusion_prediction(ml_proba, rule_score):
    
    final_score = (0.8 * ml_proba ) + (0.2 * rule_score)
    print( "final_score", final_score)
    
    if final_score >= 75 :
        return 1  # fraud
    else :
        return 0  # non fraude



# fusion des prediction : au final on a la reponse sur la fraude ou pas
def compute_rule_score( serial):
    
    score = 0
    if serial["short_message"] == 1:
        score+=20
    
    return score



# detecte la langue des reponse
def safe_detect(text):
    try:
        return 1 if detect(text) =="en" else 0
    except LangDetectException:
        return 0  # error => no english
    
# route de l' API / Endpoint 
@app.get("/prediction/{item}")
def home(item) :

    try:
        row = build_row(item)

    except:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, 
            detail="Les données sentencenlp ne sont pas au format JSON."
        )

    # overifie si colonne sentencenlp est compatible au format json
    if checkjson(row[10]) :

        #extraction de raw text
        raw_text = extract_raw_text(row[10])

        # suppression retour a la ligne dans raw_text
        raw_text = re.sub(r'\n', " ", raw_text)
       
        # identication de text generique
        is_generic  = int(is_generic_semantic(raw_text, ref_embeddings, sentce) )

        #identification de la langue de la reponse
        english = safe_detect(raw_text)

        #Nombre de mots dans raw_text
        nb_word =  len(re.split(r'\s+',raw_text))

        # short_message
        short_message = 1 if nb_word < 4 else 0 

        #### Score Regle experte
        regle_score =  compute_rule_score( {"short_message": short_message})

        ## calcul de la probabilité fraude
        ml_proba = ml_model.predict_proba( [ [ is_generic , english] ] )[0][1] * 100

     

        ## Fusion des predictions
        pred =  fusion_prediction(ml_proba, regle_score)

        # Renvoi reponse contenant is_fraud , raw_text et code de la reponse
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={"is_fraud": pred, "raw_text": raw_text, "code": 200}
        )

        
        
    else:
         raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, 
            detail="Les données sentencenlp ne sont pas au format JSON."
        )





# Test de l' API via le endpoint : http://localhost:8000/prediction/

"""
============================
      VIA UN NAVIGATEUR WEB    
============================

1 Requette http
Choisir un lien  dans la liste des liens et ensuite faites une requete vers l' API  à travers le navigateur web de votre choix .

Exemple de reponse attendue si la requete est correcte:
{
    "is_fraud":0,
    "raw_text":"I  think  that  the  most  efficient  solution  is  offering  free  helmet,  this  problem  disappears.",
    "code":200
}









"""

"""
http
"""


# Via package requests
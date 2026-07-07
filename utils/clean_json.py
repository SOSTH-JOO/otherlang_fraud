# ============================
# FILTRE RETIRE LES 
# ============================
import json
from langdetect import detect

def fusion_prediction(ml_proba, rule_score):
    
    final_score = (0.8 * ml_proba ) + (0.2 * rule_score)
    
    if final_score >= 75 :
        return 1
    else :
        return 0
    

def checkjson(string_data):   
    try:
        json.loads(string_data)
        return True
    except json.JSONDecodeError:
        return False



def compute_rule_score( serial):
    
    score = 0
    if serial["short_message"] == 1:
        score+=20
    
        
    return score


# identification de la langue parlé dans le texte
def safe_detect(text):
    try:
        return 1 if detect(text) =="en" else 0
    except LangDetectException:
        return 0  # error => no english
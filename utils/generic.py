
from sentence_transformers import SentenceTransformer
import json
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import joblib

import sys
import os



GENERIC_REFERENCES = [
    "Good  evening!","Good  evening,  everyone!","Good  job  guys!",
    "Good  morning  everyone!","Good morning guys!","Good night everyone !",
    "Good night.","Hello dear colleagues!",
    "Hello everybody. I hope you are all fine today.","Hello everyone !",
    "Hello everyone ! How are you ?","Hello everyone! Good day to you all.",
    "Hello everyone! I hope you're well today.","Hello everyone, have a excellent day!",
    "Hello family!","Hello here!","Hello!","Hello! How are you doing well",
    "I hope you're doing well","Is there anyone?","To my mind",
    "Who would like to join me to discuss the topic ?",
    "Yeah, continue telling what you think about this Man.",
    "Have a nice day!","Great article!","Thank you!"
]


model = SentenceTransformer('all-MiniLM-L6-v2')  # léger et rapide
model_sentence = joblib.dump(model, 'models/sentence_modl.pkl')

ref_embeddings = model.encode(GENERIC_REFERENCES)

def is_generic_semantic(text, ref_embeddings, model, threshold=0.82):

    emb = model.encode([text])
    scores = cosine_similarity(emb, ref_embeddings)[0]
    return scores.max() > threshold




    



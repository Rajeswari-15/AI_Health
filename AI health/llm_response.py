import google.generativeai as genai
from transformers import pipeline

genai.configure(api_key = "AIzaSyBh4szWEnu9EsNrBBV1knkBFWrrZ74kWyE")
model = genai.GenerativeModel("gemini-2.0-flash")

sen_model = pipeline("sentiment-analysis")

def generate_health_info(patient_info:dict):

    prompt = """ Now you are my health assistant
    Analyze the following patient info:
    
    Name : {patient_info["Name"]} ,
    Age : {patient_info["Age"]} ,
    Weight : {patient_info["Weight"]} ,
    Medical_History : {patient_info["history"]}
    symptoms : {patient_info["symptoms"]}

    provide:
    1.A detailed analysis of health pattern,
    2.potential risk
    3.Give me the personalised recommendations for preventing this risk and 
    4.Best drug to cure this which is risk free
    """

    response = model.generate_content(prompt)

    return response

def analyse_sentiment(text):
    sentiment = sen_model(text)
    return sentiment
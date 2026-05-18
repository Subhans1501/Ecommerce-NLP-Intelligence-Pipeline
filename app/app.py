import pickle
import re
import string
import gradio as gr
sentiment_model=pickle.load(open("C://Users//Subhan Shahid//sentiment_model.pkl", "rb"))
intent_model=pickle.load(open("C://Users//Subhan Shahid//intent_model.pkl", "rb"))
tfidf=pickle.load(open("C://Users//Subhan Shahid//tfidf_vectorizer.pkl", "rb"))
intent_vec=pickle.load(open("C://Users//Subhan Shahid//intent_vectorizer.pkl", "rb"))
nmf=pickle.load(open("C://Users//Subhan Shahid//topic_model.pkl", "rb"))
topic_vec=pickle.load(open("C://Users//Subhan Shahid//topic_vectorizer.pkl", "rb")) 
stop_words=pickle.load(open("C://Users//Subhan Shahid//stopwords.pkl", "rb"))
roman_dict = {
    "acha":"good", "bohat":"very", "bohut":"very", "bht":"very", 
    "kharab":"bad", "bekar":"bad", "zabardast":"excellent", "fazool":"bad", 
    "late":"late", "der":"late", "refund":"refund", "wapas":"return", 
    "size theek":"fit", "fit nahi":"not fit", "pasand":"like", "nahi":"not", 
    "bilkul":"absolutely", "sahi":"correct", "ghalat":"wrong"
}
def clean_text(text):
    text=str(text).lower()
    for k,v in roman_dict.items():
        text=text.replace(k,v)
    text=re.sub(r"http\S+","",text)
    text=re.sub(r"\d+","",text)
    text=text.translate(str.maketrans("","",string.punctuation))
    words=text.split()
    words=[w for w in words if w not in stop_words]
    return " ".join(words)
def analyze(text):
    clean=clean_text(text)
    vec_s=tfidf.transform([clean])
    sentiment=sentiment_model.predict(vec_s)[0]
    v_i=intent_vec.transform([clean])
    intent=intent_model.predict(v_i)[0]
    v_t=topic_vec.transform([clean])
    topic_array=nmf.transform(v_t)
    topic_id=topic_array.argmax() + 1
    topic_names = {
        1: "Product Quality",
        2: "Fit and Size Issues",
        3: "Style & Appearance",
        4: "Delivery & Logistics",
        5: "Overall Satisfaction"
    }
    topic_result=topic_names.get(topic_id,f"Topic {topic_id}")
    return sentiment.title(),intent.title(),topic_result
ui=gr.Interface(
    fn=analyze,
    inputs=gr.Textbox(lines=3,placeholder="Enter a customer review (English or Roman Urdu)...", label="text"),
    outputs=[
        gr.Textbox(label="Predicted Sentiment"),
        gr.Textbox(label="Predicted Intent"),
        gr.Textbox(label="Identified Topic")
    ],
    title="Customer Review Intelligence System"
)
ui.launch()
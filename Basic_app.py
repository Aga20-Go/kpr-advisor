from google import genai 
import streamlit as st 

st.set_page_config(page_title="KPR Chat", page_icon="💬")
st.title("💬 KPR Chatbot")

client = genai(api_key=st.secret["Google_API_KEY"])
    
    
    
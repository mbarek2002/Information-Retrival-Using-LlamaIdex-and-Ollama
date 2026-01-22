import os
from dotenv import load_dotenv
import sys

from llama_index.llms.gemini import Gemini
from IPython.display import Markdown, display
import google.generativeai as genai
from exception import customexception
from logger import logging
from llama_index.llms.ollama import Ollama

load_dotenv()

GOOGLE_API_KEY=os.getenv("GOOGLE_API_KEY")

genai.configure(api_key=GOOGLE_API_KEY)

def load_model():
    
    """
    Loads a Gemini-Pro model for natural language processing.

    Returns:
    - Gemini: An instance of the Gemini class initialized with the 'gemini-pro' model.
    """
    try:
        # model=Gemini(models='gemini-pro',api_key=GOOGLE_API_KEY)
        llm_mistral = Ollama(
            model="mistral:latest",       
            request_timeout=120.0,        
            context_window=4096           
        )
        return llm_mistral
    except Exception as e:
        raise customexception(e,sys)
        
import os
from dotenv import load_dotenv
import requests
from bs4 import BeautifulSoup
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

# --- ΡΥΘΜΙΣΕΙΣ ---
load_dotenv()

# Αρχικοποίηση του Gemini Flash
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.7,
    convert_system_message_to_human=True
)

app = FastAPI()

# Τι περιμένουμε από το Make.com (Input)
class RequestData(BaseModel):
    url: str

# Τι δομή θέλουμε να έχει η απάντηση (Output JSON structure)
# Ορίζουμε τον parser για να πάρουμε καθαρό JSON
parser = JsonOutputParser()

# Το Prompt: Ο ρόλος του Analyst
template = """
You are a Senior Investment Analyst for a Private Equity fund.
Your task is to analyze the content of a target company's website.

Target URL: {url}
Website Content:
{text_content}

---
Please provide a structured analysis in valid JSON format with the following keys:
1. "summary": A brief executive summary (max 3 sentences).
2. "value_proposition": What problem do they solve?
3. "tech_stack": Mention any specific technologies or AI frameworks they use (if found).
4. "risk_factors": Potential weaknesses or vague claims.
5. "verdict": Your professional opinion (Strong Fit / Needs Investigation / Pass).

Respond ONLY with the JSON.
"""

prompt = ChatPromptTemplate.from_template(template)
chain = prompt | llm | parser

# --- HELPER FUNCTION: SCRAPING ---
def scrape_website(url: str):
    try:
        # Προσποιούμαστε ότι είμαστε browser για να μην μας μπλοκάρουν
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Καθαρίζουμε το κείμενο (αφαιρούμε scripts/styles)
        for script in soup(["script", "style"]):
            script.extract()
            
        text = soup.get_text()
        
        # Αφαιρούμε τα πολλά κενά
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        clean_text = '\n'.join(chunk for chunk in chunks if chunk)
        
        return clean_text[:50000] # Κόβουμε στους 50k χαρακτήρες για ασφάλεια (το Flash αντέχει και παραπάνω)
    except Exception as e:
        print(f"Scraping Error: {e}")
        return None

# --- API ENDPOINT ---
@app.post("/analyze")
async def analyze(data: RequestData):
    print(f"Analyzing URL: {data.url}")
    
    # 1. Scrape
    content = scrape_website(data.url)
    if not content:
        raise HTTPException(status_code=400, detail="Could not scrape website. Usually blocked by security.")

    # 2. Analyze with Gemini
    try:
        result = chain.invoke({"url": data.url, "text_content": content})
        return result
    except Exception as e:
        print(f"AI Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Για να τρέξει: uvicorn main:app --reload
# backend.py
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict, Optional
from utils import ProductAnalyzer
from dotenv import load_dotenv
import os

# Load API keys
load_dotenv()
groq_key = os.getenv("GROQ_API_KEY")
serp_key = os.getenv("SERP_API_KEY")

# Initialize FastAPI
app = FastAPI(
    title="Product Analyzer API",
    description="Backend service for analyzing product reviews, sentiment, and recommendations",
    version="1.0.0"
)

# ---------- Request & Response Models ----------
class ProductRequest(BaseModel):
    products: List[str]
    budget: Optional[float] = None

class ProductResponse(BaseModel):
    sentiments: Dict[str, float]
    features: Dict[str, List[str]]
    recommendation: str
    alternative: Optional[str] = None

# ---------- API Endpoint ----------
@app.post("/analyze", response_model=ProductResponse)
def analyze_products(request: ProductRequest):
    analyzer = ProductAnalyzer(groq_api_key=groq_key, serp_api_key=serp_key)
    results = analyzer.compare_products(request.products, request.budget)

    return {
        "sentiments": results.get("sentiments", {}),
        "features": results.get("features", {}),
        "recommendation": results.get("best_product"),
        "alternative": results.get("budget_alternative")
    }

# ---------- Root ----------
@app.get("/")
def root():
    return {"message": "Welcome to Product Analyzer API. Use /analyze to compare products."}

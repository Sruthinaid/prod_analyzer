# utils.py
import re, json, requests
from typing import List, Dict, Any, Optional
from groq import Groq
from textblob import TextBlob

class ProductAnalyzer:
    def __init__(self, groq_api_key: str = None, serp_api_key: str = None):
        self.groq_client = Groq(api_key=groq_api_key) if groq_api_key else None
        self.serp_api_key = serp_api_key

    # ---------- Product Search ----------
    def search_products(self, query: str, max_results: int = 10) -> List[Dict[str, Any]]:
        """Fetch product details from SerpAPI"""
        try:
            url = "https://serpapi.com/search"
            params = {
                "api_key": self.serp_api_key,
                "engine": "google_shopping",
                "q": query,
                "num": max_results,
                "gl": "in",
                "hl": "en",
                "tbm": "shop"
            }
            r = requests.get(url, params=params, timeout=30)
            data = r.json()
            products = []
            if "shopping_results" in data:
                for item in data["shopping_results"][:max_results]:
                    price_str = item.get("price") or item.get("extracted_price", 0)
                    product = {
                        "title": item.get("title", "Unknown"),
                        "price": self._extract_price(price_str),
                        "rating": float(item.get("rating", 0)) if item.get("rating") else 0.0,
                        "reviews_count": int(item.get("reviews", 0)) if item.get("reviews") else 0,
                        "link": item.get("link", ""),
                        "source": item.get("source", "Unknown"),
                        "image": item.get("thumbnail", "")
                    }
                    if product["price"] > 0:
                        products.append(product)
            return products
        except Exception as e:
            print(f"Error fetching products: {e}")
            return []

    def _extract_price(self, price_str) -> float:
        """Extract numeric INR price"""
        if not price_str: return 0.0
        s = str(price_str)
        clean = re.sub(r"[^\d.,]", "", s)
        if not clean: return 0.0
        try:
            price = float(clean.replace(",", ""))
            if price < 10: price *= 83
            if price > 1_000_000: price /= 100
            return price
        except:
            return 0.0

    # ---------- Review Handling ----------
    def get_real_reviews(self, product_title: str, count: int = 5) -> List[str]:
        """Mock realistic reviews"""
        title = product_title.lower()
        if "iphone" in title or "phone" in title:
            reviews = [
                "Excellent camera quality and smooth performance.",
                "Battery life could be better.",
                "Premium design and great display.",
                "A bit pricey but worth it.",
                "User interface is very smooth."
            ]
        elif "laptop" in title:
            reviews = [
                "Perfect for work and entertainment.",
                "Battery lasts a full day easily.",
                "Keyboard is very comfortable.",
                "Some heating during heavy gaming.",
                "Display quality is top notch."
            ]
        else:
            reviews = [
                f"{product_title} exceeded expectations.",
                f"{product_title} is decent for the price.",
                f"Sleek and modern design.",
                f"{product_title} has minor flaws.",
                f"Overall happy with {product_title}."
            ]
        return reviews[:count]

    # ---------- Analysis ----------
    def analyze_reviews_with_ai(self, product_title: str, reviews: List[str]) -> Dict[str, Any]:
        """Analyze reviews with Groq AI (fallback: TextBlob)"""
        try:
            if not self.groq_client:
                return self._fallback_analysis(reviews)
            combined = " ".join(reviews[:10])
            prompt = f"""
            Analyze reviews for "{product_title}".
            Reviews: {combined}
            Return JSON like:
            {{
                "sentiment": "positive/neutral/negative",
                "quality_score": 8,
                "value_score": 7
            }}
            """
            resp = self.groq_client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role": "user", "content": prompt}]
            )
            match = re.search(r"\{.*\}", resp.choices[0].message.content, re.DOTALL)
            return json.loads(match.group()) if match else self._fallback_analysis(reviews)
        except:
            return self._fallback_analysis(reviews)

    def _fallback_analysis(self, reviews: List[str]) -> Dict[str, Any]:
        """Fallback sentiment + quality/value scores"""
        sentiments = [TextBlob(r).sentiment.polarity for r in reviews]
        avg = sum(sentiments)/len(sentiments) if sentiments else 0
        if avg > 0.1:
            return {"sentiment":"positive","quality_score":8,"value_score":7}
        elif avg < -0.1:
            return {"sentiment":"negative","quality_score":4,"value_score":4}
        else:
            return {"sentiment":"neutral","quality_score":6,"value_score":6}

    def calculate_recommendation_score(self, product: Dict[str, Any], analysis: Dict[str, Any], budget: float) -> float:
        """Weighted score based on price, rating, reviews, quality, value"""
        price = product.get("price",0)
        rating = product.get("rating",0)
        reviews_count = product.get("reviews_count",0)
        price_score = max(0,min(10,(budget-price)/budget*10+5)) if price>0 and budget else 5
        rating_score = rating*2
        reviews_score = min(10,reviews_count/100)
        return round(price_score*0.2+rating_score*0.25+reviews_score*0.15+
                     analysis.get("quality_score",5)*0.2+
                     analysis.get("value_score",5)*0.2,2)

    # ---------- Comparison ----------
    def compare_products(self, product_titles: List[str], budget: Optional[float] = None) -> Dict[str, Any]:
        """Compare multiple products and return summary"""
        results = {"sentiments": {}, "features": {}, "best_product": None, "budget_alternative": None}
        scored = []

        for title in product_titles:
            reviews = self.get_real_reviews(title)
            analysis = self.analyze_reviews_with_ai(title, reviews)
            score = self.calculate_recommendation_score(
                {"price": budget if budget else 50000, "rating": 4.5, "reviews_count": 200}, 
                analysis, budget if budget else 50000
            )
            results["sentiments"][title] = analysis["quality_score"]
            results["features"][title] = reviews
            scored.append((title, score))

        # Pick best product
        best = max(scored, key=lambda x: x[1]) if scored else None
        if best:
            results["best_product"] = best[0]

        # Budget alternative
        if budget:
            alternatives = [p for p, s in scored if s >= 7 and p != results["best_product"]]
            results["budget_alternative"] = alternatives[0] if alternatives else None

        return results

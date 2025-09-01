# app.py
import os
import requests
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from dotenv import load_dotenv

# Load .env
load_dotenv()

AZURE_PREDICTION_KEY = os.getenv("AZURE_PREDICTION_KEY")
AZURE_PROJECT_ID = os.getenv("AZURE_PROJECT_ID")
AZURE_ITERATION_NAME = os.getenv("AZURE_ITERATION_NAME", "Iteration1")
USDA_API_KEY = os.getenv("USDA_API_KEY")
PREDICT_URL = os.getenv("AZURE_PREDICTION_URL")

app = FastAPI(title="Food Recognition API", version="1.0")


def predict_food(image_bytes: bytes):
    headers = {
        "Prediction-Key": AZURE_PREDICTION_KEY,
        "Content-Type": "application/octet-stream",
    }
    try:
        r = requests.post(PREDICT_URL, headers=headers, data=image_bytes, timeout=20)
        r.raise_for_status()
    except requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"Azure request failed: {e}")

    data = r.json()
    preds = data.get("predictions", [])
    if not preds:
        return None, None

    top = preds[0]
    return top["tagName"], top["probability"]


def get_nutrition(food_name: str):
    params = {
        "query": food_name,
        "api_key": USDA_API_KEY,
        "pageSize": 1,
    }
    try:
        r = requests.get("https://api.nal.usda.gov/fdc/v1/foods/search", params=params, timeout=20)
        r.raise_for_status()
    except requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"USDA request failed: {e}")

    data = r.json()
    foods = data.get("foods", [])
    if not foods:
        return None

    nutrients = foods[0].get("foodNutrients", [])
    return {
        "fdcId": foods[0].get("fdcId"),
        "description": foods[0].get("description"),
        "dataType": foods[0].get("dataType"),
        "brandName": foods[0].get("brandOwner") or foods[0].get("brandName"),
        "nutrients": [
            {
                "name": n.get("nutrientName"),
                "unit": n.get("unitName"),
                "value": n.get("value"),
            }
            for n in nutrients
        ],
    }


@app.post("/predict")
async def predict_route(file: UploadFile = File(...)):
    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(status_code=400, detail="Only JPEG/PNG supported.")

    contents = await file.read()

    # Step 1: Predict food name
    dish, confidence = predict_food(contents)
    if not dish:
        return JSONResponse(
            content={"dish": None, "confidence": None, "nutrition": None, "note": "No prediction"},
            status_code=200,
        )

    # Step 2: Get nutrition
    nutrition = get_nutrition(dish)

    return {
        "dish": dish,
        "confidence": round(confidence, 4),
        "nutrition": nutrition,
    }

"""
nutrition_db.py
Food Nutrition Database - 30+ Common Indian Food Items
Each item contains per-100g nutritional values.
"""

import pandas as pd
import os

FOOD_DATABASE = [
    {"food_name": "Rice (Cooked)",        "calories": 130, "protein_g": 2.7,  "iron_mg": 0.2,  "vitamin_c_mg": 0,    "fiber_g": 0.4, "carbs_g": 28.2, "fat_g": 0.3},
    {"food_name": "Whole Wheat Chapati",  "calories": 297, "protein_g": 10.6, "iron_mg": 3.5,  "vitamin_c_mg": 0,    "fiber_g": 12.2,"carbs_g": 57.5, "fat_g": 1.7},
    {"food_name": "Dal (Lentils)",        "calories": 116, "protein_g": 9.0,  "iron_mg": 3.3,  "vitamin_c_mg": 1.5,  "fiber_g": 7.9, "carbs_g": 20.1, "fat_g": 0.4},
    {"food_name": "Paneer",               "calories": 265, "protein_g": 18.3, "iron_mg": 0.3,  "vitamin_c_mg": 0,    "fiber_g": 0,   "carbs_g": 1.2,  "fat_g": 20.8},
    {"food_name": "Chicken (Cooked)",     "calories": 239, "protein_g": 27.3, "iron_mg": 1.3,  "vitamin_c_mg": 0,    "fiber_g": 0,   "carbs_g": 0,    "fat_g": 13.6},
    {"food_name": "Egg (Boiled)",         "calories": 155, "protein_g": 13.0, "iron_mg": 1.2,  "vitamin_c_mg": 0,    "fiber_g": 0,   "carbs_g": 1.1,  "fat_g": 11.0},
    {"food_name": "Spinach (Palak)",      "calories": 23,  "protein_g": 2.9,  "iron_mg": 2.7,  "vitamin_c_mg": 28.1, "fiber_g": 2.2, "carbs_g": 3.6,  "fat_g": 0.4},
    {"food_name": "Tomato",               "calories": 18,  "protein_g": 0.9,  "iron_mg": 0.3,  "vitamin_c_mg": 13.7, "fiber_g": 1.2, "carbs_g": 3.9,  "fat_g": 0.2},
    {"food_name": "Potato (Boiled)",      "calories": 77,  "protein_g": 2.0,  "iron_mg": 0.3,  "vitamin_c_mg": 13.0, "fiber_g": 1.8, "carbs_g": 17.5, "fat_g": 0.1},
    {"food_name": "Banana",               "calories": 89,  "protein_g": 1.1,  "iron_mg": 0.3,  "vitamin_c_mg": 8.7,  "fiber_g": 2.6, "carbs_g": 22.8, "fat_g": 0.3},
    {"food_name": "Apple",                "calories": 52,  "protein_g": 0.3,  "iron_mg": 0.1,  "vitamin_c_mg": 4.6,  "fiber_g": 2.4, "carbs_g": 13.8, "fat_g": 0.2},
    {"food_name": "Orange",               "calories": 47,  "protein_g": 0.9,  "iron_mg": 0.1,  "vitamin_c_mg": 53.2, "fiber_g": 2.4, "carbs_g": 11.8, "fat_g": 0.1},
    {"food_name": "Guava",                "calories": 68,  "protein_g": 2.6,  "iron_mg": 0.3,  "vitamin_c_mg": 228.3,"fiber_g": 5.4, "carbs_g": 14.3, "fat_g": 1.0},
    {"food_name": "Milk (Full Fat)",      "calories": 61,  "protein_g": 3.2,  "iron_mg": 0.0,  "vitamin_c_mg": 0,    "fiber_g": 0,   "carbs_g": 4.8,  "fat_g": 3.3},
    {"food_name": "Curd (Yogurt)",        "calories": 59,  "protein_g": 3.5,  "iron_mg": 0.1,  "vitamin_c_mg": 0.5,  "fiber_g": 0,   "carbs_g": 4.7,  "fat_g": 3.3},
    {"food_name": "Rajma (Kidney Beans)", "calories": 127, "protein_g": 8.7,  "iron_mg": 2.9,  "vitamin_c_mg": 1.2,  "fiber_g": 6.4, "carbs_g": 22.8, "fat_g": 0.5},
    {"food_name": "Chana Dal",            "calories": 164, "protein_g": 8.9,  "iron_mg": 1.7,  "vitamin_c_mg": 0,    "fiber_g": 7.6, "carbs_g": 27.0, "fat_g": 2.7},
    {"food_name": "Beetroot",             "calories": 43,  "protein_g": 1.6,  "iron_mg": 0.8,  "vitamin_c_mg": 4.9,  "fiber_g": 2.8, "carbs_g": 9.6,  "fat_g": 0.2},
    {"food_name": "Dates",                "calories": 277, "protein_g": 1.8,  "iron_mg": 0.9,  "vitamin_c_mg": 0,    "fiber_g": 6.7, "carbs_g": 75.0, "fat_g": 0.2},
    {"food_name": "Almonds",              "calories": 579, "protein_g": 21.2, "iron_mg": 3.7,  "vitamin_c_mg": 0,    "fiber_g": 12.5,"carbs_g": 21.6, "fat_g": 49.9},
    {"food_name": "Peanuts",              "calories": 567, "protein_g": 25.8, "iron_mg": 4.6,  "vitamin_c_mg": 0,    "fiber_g": 8.5, "carbs_g": 16.1, "fat_g": 49.2},
    {"food_name": "Oats",                 "calories": 389, "protein_g": 16.9, "iron_mg": 4.7,  "vitamin_c_mg": 0,    "fiber_g": 10.6,"carbs_g": 66.3, "fat_g": 6.9},
    {"food_name": "Poha (Flattened Rice)","calories": 110, "protein_g": 2.0,  "iron_mg": 2.0,  "vitamin_c_mg": 0,    "fiber_g": 1.0, "carbs_g": 23.0, "fat_g": 1.5},
    {"food_name": "Upma (Semolina)",      "calories": 160, "protein_g": 4.0,  "iron_mg": 1.0,  "vitamin_c_mg": 0,    "fiber_g": 1.5, "carbs_g": 30.0, "fat_g": 4.0},
    {"food_name": "Idli",                 "calories": 58,  "protein_g": 2.0,  "iron_mg": 0.4,  "vitamin_c_mg": 0,    "fiber_g": 0.4, "carbs_g": 12.0, "fat_g": 0.3},
    {"food_name": "Dosa",                 "calories": 168, "protein_g": 3.9,  "iron_mg": 0.9,  "vitamin_c_mg": 0,    "fiber_g": 0.9, "carbs_g": 30.0, "fat_g": 3.7},
    {"food_name": "Sambar",               "calories": 46,  "protein_g": 2.5,  "iron_mg": 1.2,  "vitamin_c_mg": 5.0,  "fiber_g": 3.5, "carbs_g": 8.0,  "fat_g": 0.5},
    {"food_name": "Palak Paneer",         "calories": 210, "protein_g": 10.5, "iron_mg": 2.5,  "vitamin_c_mg": 14.0, "fiber_g": 2.0, "carbs_g": 10.0, "fat_g": 14.0},
    {"food_name": "Moong Dal",            "calories": 105, "protein_g": 7.0,  "iron_mg": 1.4,  "vitamin_c_mg": 1.0,  "fiber_g": 5.5, "carbs_g": 18.0, "fat_g": 0.4},
    {"food_name": "Aloo Gobi",            "calories": 95,  "protein_g": 2.5,  "iron_mg": 0.5,  "vitamin_c_mg": 35.0, "fiber_g": 3.0, "carbs_g": 16.0, "fat_g": 3.0},
    {"food_name": "Mixed Vegetable Curry","calories": 80,  "protein_g": 2.3,  "iron_mg": 1.0,  "vitamin_c_mg": 18.0, "fiber_g": 3.5, "carbs_g": 13.0, "fat_g": 2.5},
    {"food_name": "Fish (Rohu/Pomfret)",  "calories": 146, "protein_g": 21.5, "iron_mg": 1.0,  "vitamin_c_mg": 0,    "fiber_g": 0,   "carbs_g": 0,    "fat_g": 6.5},
    {"food_name": "Soya Chunks",          "calories": 345, "protein_g": 52.0, "iron_mg": 10.4, "vitamin_c_mg": 0,    "fiber_g": 13.0,"carbs_g": 33.0, "fat_g": 0.5},
    {"food_name": "Amla (Gooseberry)",    "calories": 44,  "protein_g": 0.9,  "iron_mg": 0.3,  "vitamin_c_mg": 445.0,"fiber_g": 4.3, "carbs_g": 10.2, "fat_g": 0.1},
    {"food_name": "Broccoli",             "calories": 34,  "protein_g": 2.8,  "iron_mg": 0.7,  "vitamin_c_mg": 89.2, "fiber_g": 2.6, "carbs_g": 6.6,  "fat_g": 0.4},
]

RECOMMENDED_DAILY_VALUES = {
    "calories":    2000,
    "protein_g":   50,
    "iron_mg":     18,
    "vitamin_c_mg":65,
    "fiber_g":     25,
    "carbs_g":     300,
    "fat_g":       65,
}

def get_food_df():
    """Return the food database as a Pandas DataFrame."""
    return pd.DataFrame(FOOD_DATABASE)

def get_food_names():
    """Return a sorted list of all food names."""
    return sorted([item["food_name"] for item in FOOD_DATABASE])

def get_food_info(food_name: str) -> dict:
    """Return nutritional info for a given food name."""
    for item in FOOD_DATABASE:
        if item["food_name"] == food_name:
            return item
    return {}

def save_food_database_csv(path: str = "data/food_database.csv"):
    """Save the food database to a CSV file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df = get_food_df()
    df.to_csv(path, index=False)
    print(f"[nutrition_db] Food database saved → {path}")

if __name__ == "__main__":
    save_food_database_csv()
    print(get_food_df().to_string())

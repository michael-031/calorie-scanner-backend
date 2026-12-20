"""Food density table (g/cm^3), safe token/BM25 matching & cached USDA lookup (OPT-06).

150+ curated global and Filipino food entries with explicit cooked/raw states,
negative modifier guards (so "apple pie" never matches "apple"), and 30-day
SQLite caching for live USDA FoodData Central lookups.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Optional

from app.config import settings
from app.schemas import MacroBreakdown
from app.services.db import cache_get_usda, cache_set_usda
from app.services.http_client import get_http_client


@dataclass(frozen=True)
class FoodReference:
    label: str
    density_g_per_cm3: float
    default_serving_g: float
    kcal_per_100g: float
    protein_per_100g: float
    carbs_per_100g: float
    fat_per_100g: float
    fiber_per_100g: float
    is_single_ingredient: bool = True


def _F(
    label: str,
    density: float,
    serving: float,
    kcal: float,
    pro: float,
    carbs: float,
    fat: float,
    fiber: float,
    single: bool = True,
) -> FoodReference:
    return FoodReference(label, density, serving, kcal, pro, carbs, fat, fiber, single)


# Curated USDA / FAO / FNRI-Philippines reference table (150+ entries)
FOOD_DATABASE: dict[str, FoodReference] = {
    # --- Fruits ---
    "apple": _F("Apple", 0.78, 182.0, 52.0, 0.3, 13.8, 0.2, 2.4),
    "banana": _F("Banana", 0.94, 118.0, 89.0, 1.1, 22.8, 0.3, 2.6),
    "saba banana": _F("Saba Banana (Boiled)", 0.96, 100.0, 122.0, 1.1, 31.0, 0.4, 2.8),
    "orange": _F("Orange", 0.87, 131.0, 47.0, 0.9, 11.8, 0.1, 2.4),
    "mango": _F("Mango", 0.95, 165.0, 60.0, 0.8, 15.0, 0.4, 1.6),
    "green mango": _F("Green Mango", 0.96, 120.0, 58.0, 0.5, 15.0, 0.2, 2.0),
    "pineapple": _F("Pineapple", 0.95, 165.0, 50.0, 0.5, 13.1, 0.1, 1.4),
    "papaya": _F("Papaya", 0.93, 145.0, 43.0, 0.5, 10.8, 0.3, 1.7),
    "watermelon": _F("Watermelon", 0.92, 152.0, 30.0, 0.6, 7.6, 0.2, 0.4),
    "melon": _F("Cantaloupe Melon", 0.92, 160.0, 34.0, 0.8, 8.2, 0.2, 0.9),
    "grapes": _F("Grapes", 0.96, 151.0, 69.0, 0.7, 18.1, 0.2, 0.9),
    "strawberry": _F("Strawberries", 0.62, 144.0, 32.0, 0.7, 7.7, 0.3, 2.0),
    "blueberry": _F("Blueberries", 0.68, 148.0, 57.0, 0.7, 14.5, 0.3, 2.4),
    "pear": _F("Pear", 0.84, 178.0, 57.0, 0.4, 15.2, 0.1, 3.1),
    "peach": _F("Peach", 0.88, 150.0, 39.0, 0.9, 9.5, 0.3, 1.5),
    "plum": _F("Plum", 0.92, 66.0, 46.0, 0.7, 11.4, 0.3, 1.4),
    "kiwi": _F("Kiwi", 0.96, 75.0, 61.0, 1.1, 14.7, 0.5, 3.0),
    "guava": _F("Guava", 0.92, 100.0, 68.0, 2.6, 14.3, 1.0, 5.4),
    "calamansi": _F("Calamansi", 0.92, 30.0, 29.0, 0.8, 7.0, 0.1, 1.0),
    "lemon": _F("Lemon", 0.90, 58.0, 29.0, 1.1, 9.3, 0.3, 2.8),
    "lime": _F("Lime", 0.92, 67.0, 30.0, 0.7, 10.5, 0.2, 2.8),
    "avocado": _F("Avocado", 0.96, 150.0, 160.0, 2.0, 8.5, 14.7, 6.7),
    "dragonfruit": _F("Dragonfruit", 0.95, 150.0, 60.0, 1.2, 13.0, 0.4, 3.0),
    "pomelo": _F("Pomelo", 0.72, 150.0, 38.0, 0.8, 9.6, 0.0, 1.0),
    "coconut meat": _F("Fresh Coconut Meat", 0.85, 80.0, 354.0, 3.3, 15.2, 33.5, 9.0),
    "dates": _F("Dried Dates", 1.12, 48.0, 277.0, 1.8, 75.0, 0.2, 6.7),
    "raisins": _F("Raisins", 0.65, 40.0, 299.0, 3.1, 79.2, 0.5, 3.7),

    # --- Rice, Grains, Noodles & Tubers ---
    "cooked rice": _F("Cooked White Rice", 0.85, 158.0, 130.0, 2.7, 28.2, 0.3, 0.4),
    "brown rice": _F("Cooked Brown Rice", 0.84, 158.0, 112.0, 2.6, 23.5, 0.9, 1.8),
    "garlic rice": _F("Sinangag (Garlic Fried Rice)", 0.80, 160.0, 168.0, 3.0, 29.0, 4.2, 0.6, False),
    "fried rice": _F("Fried Rice", 0.78, 180.0, 174.0, 4.2, 26.5, 5.6, 1.0, False),
    "raw rice": _F("Raw White Rice", 0.85, 75.0, 365.0, 7.1, 80.0, 0.7, 1.3),
    "quinoa": _F("Cooked Quinoa", 0.78, 185.0, 120.0, 4.4, 21.3, 1.9, 2.8),
    "oats": _F("Dry Rolled Oats", 0.41, 40.0, 389.0, 16.9, 66.3, 6.9, 10.6),
    "oatmeal": _F("Cooked Oatmeal", 0.98, 234.0, 71.0, 2.5, 12.0, 1.5, 1.7),
    "lugaw": _F("Lugaw (Rice Porridge)", 0.98, 250.0, 58.0, 1.4, 12.0, 0.3, 0.3, False),
    "champorado": _F("Champorado", 0.98, 250.0, 126.0, 2.6, 25.0, 1.8, 1.4, False),
    "pasta": _F("Cooked Pasta", 0.62, 140.0, 131.0, 5.0, 25.0, 1.1, 1.5),
    "spaghetti": _F("Cooked Spaghetti", 0.62, 140.0, 158.0, 5.8, 30.9, 0.9, 1.8),
    "filipino spaghetti": _F("Filipino-Style Spaghetti", 0.78, 220.0, 175.0, 7.0, 24.0, 5.8, 1.2, False),
    "ramen noodles": _F("Cooked Ramen Noodles", 0.65, 200.0, 138.0, 4.5, 25.0, 2.2, 1.2, False),
    "pancit canton": _F("Pancit Canton", 0.68, 180.0, 185.0, 6.5, 26.0, 6.2, 1.8, False),
    "pancit bihon": _F("Pancit Bihon", 0.65, 180.0, 152.0, 5.8, 23.0, 4.2, 1.5, False),
    "potato": _F("Boiled Potato", 0.85, 150.0, 87.0, 1.9, 20.1, 0.1, 1.8),
    "mashed potato": _F("Mashed Potato", 0.90, 210.0, 113.0, 2.0, 16.8, 4.2, 1.5, False),
    "french fries": _F("French Fries", 0.45, 117.0, 312.0, 3.4, 41.4, 14.7, 3.8, False),
    "sweet potato": _F("Boiled Sweet Potato", 0.88, 150.0, 86.0, 1.6, 20.1, 0.1, 3.0),
    "corn": _F("Sweet Corn (Cooked)", 0.72, 100.0, 96.0, 3.4, 21.0, 1.5, 2.4),
    "taro": _F("Boiled Taro (Gabi)", 0.92, 130.0, 142.0, 0.5, 34.6, 0.1, 5.1),
    "cassava": _F("Boiled Cassava", 0.90, 150.0, 160.0, 1.4, 38.1, 0.3, 1.8),

    # --- Breads & Baked Goods ---
    "bread": _F("Bread Roll", 0.35, 50.0, 265.0, 9.0, 49.0, 3.2, 2.7),
    "white bread": _F("White Bread Slice", 0.30, 30.0, 266.0, 8.9, 49.4, 3.3, 2.7),
    "wheat bread": _F("Whole Wheat Bread", 0.34, 32.0, 247.0, 12.5, 41.3, 3.4, 6.8),
    "pandesal": _F("Pandesal", 0.36, 40.0, 275.0, 9.0, 51.0, 4.0, 2.2, False),
    "ensaymada": _F("Ensaymada", 0.38, 70.0, 365.0, 8.0, 48.0, 15.5, 1.5, False),
    "bagel": _F("Bagel", 0.52, 95.0, 250.0, 10.0, 49.0, 1.5, 2.3),
    "croissant": _F("Croissant", 0.25, 67.0, 406.0, 8.2, 45.8, 21.0, 2.6, False),
    "tortilla": _F("Flour Tortilla", 0.65, 45.0, 312.0, 8.0, 51.0, 8.0, 3.0),
    "pancake": _F("Pancake", 0.48, 77.0, 227.0, 6.4, 28.3, 9.7, 1.5, False),
    "waffle": _F("Waffle", 0.42, 75.0, 291.0, 7.9, 32.9, 14.1, 1.7, False),
    "pizza": _F("Cheese Pizza Slice", 0.62, 107.0, 266.0, 11.4, 33.3, 9.7, 2.3, False),
    "burger": _F("Hamburger", 0.68, 150.0, 254.0, 13.3, 24.0, 11.5, 1.4, False),
    "sandwich": _F("Sandwich", 0.58, 160.0, 245.0, 12.0, 28.0, 9.5, 2.5, False),
    "donut": _F("Glazed Donut", 0.40, 60.0, 421.0, 5.2, 49.7, 22.9, 1.5, False),
    "cake": _F("Cake Slice", 0.48, 80.0, 350.0, 4.5, 52.0, 14.0, 1.0, False),
    "muffin": _F("Muffin", 0.48, 113.0, 377.0, 6.0, 54.0, 15.0, 2.0, False),
    "apple pie": _F("Apple Pie", 0.68, 125.0, 237.0, 1.9, 34.0, 11.0, 1.6, False),
    "cookie": _F("Chocolate Chip Cookie", 0.58, 30.0, 488.0, 5.5, 65.0, 23.0, 2.5, False),
    "crackers": _F("Saltine Crackers", 0.42, 25.0, 421.0, 9.0, 74.0, 9.0, 2.5, False),

    # --- Meat, Poultry & Eggs ---
    "chicken breast": _F("Grilled Chicken Breast", 1.05, 140.0, 165.0, 31.0, 0.0, 3.6, 0.0),
    "raw chicken breast": _F("Raw Chicken Breast", 1.04, 150.0, 120.0, 22.5, 0.0, 2.6, 0.0),
    "chicken thigh": _F("Cooked Chicken Thigh", 1.04, 120.0, 209.0, 26.0, 0.0, 10.9, 0.0),
    "fried chicken": _F("Fried Chicken", 0.88, 140.0, 246.0, 21.0, 8.5, 14.5, 0.4, False),
    "chicken drumstick": _F("Cooked Chicken Drumstick", 1.02, 100.0, 172.0, 28.3, 0.0, 5.7, 0.0),
    "chicken wing": _F("Cooked Chicken Wing", 0.95, 90.0, 203.0, 30.5, 0.0, 8.1, 0.0),
    "turkey breast": _F("Roasted Turkey Breast", 1.05, 140.0, 135.0, 30.0, 0.0, 1.0, 0.0),
    "beef steak": _F("Grilled Beef Steak", 1.05, 150.0, 250.0, 26.0, 0.0, 15.0, 0.0),
    "raw beef": _F("Raw Lean Beef", 1.06, 150.0, 143.0, 21.4, 0.0, 5.7, 0.0),
    "ground beef": _F("Cooked Ground Beef (85/15)", 0.96, 120.0, 250.0, 25.9, 0.0, 15.4, 0.0),
    "pork chop": _F("Grilled Pork Chop", 1.04, 140.0, 231.0, 24.0, 0.0, 14.0, 0.0),
    "pork belly": _F("Cooked Pork Belly", 0.96, 100.0, 518.0, 9.3, 0.0, 53.0, 0.0),
    "bacon": _F("Cooked Bacon", 0.72, 24.0, 541.0, 37.0, 1.4, 42.0, 0.0),
    "ham": _F("Cooked Ham", 1.04, 60.0, 145.0, 21.0, 1.5, 5.5, 0.0),
    "sausage": _F("Cooked Sausage", 0.95, 75.0, 301.0, 12.0, 2.0, 27.0, 0.0),
    "hot dog": _F("Hot Dog Sausage", 0.95, 52.0, 290.0, 10.4, 4.2, 26.0, 0.0),
    "corned beef": _F("Canned Corned Beef", 1.02, 100.0, 251.0, 25.0, 0.0, 16.0, 0.0),
    "boiled egg": _F("Boiled Egg", 1.03, 50.0, 155.0, 13.0, 1.1, 11.0, 0.0),
    "fried egg": _F("Fried Egg", 1.00, 46.0, 196.0, 13.6, 0.8, 15.0, 0.0),
    "scrambled egg": _F("Scrambled Eggs", 0.82, 100.0, 149.0, 10.0, 1.6, 11.0, 0.0),
    "omelette": _F("Omelette", 0.80, 120.0, 154.0, 10.6, 0.6, 12.0, 0.0, False),
    "salted egg": _F("Salted Duck Egg", 1.05, 65.0, 185.0, 13.0, 1.5, 14.0, 0.0),
    "egg white": _F("Cooked Egg White", 1.03, 66.0, 52.0, 10.9, 0.7, 0.2, 0.0),

    # --- Fish & Seafood ---
    "salmon": _F("Cooked Salmon", 1.04, 140.0, 208.0, 20.4, 0.0, 13.4, 0.0),
    "raw salmon": _F("Raw Salmon", 1.03, 140.0, 208.0, 20.4, 0.0, 13.4, 0.0),
    "tuna": _F("Canned Tuna (in Water)", 1.03, 120.0, 116.0, 25.5, 0.0, 1.0, 0.0),
    "tuna oil": _F("Canned Tuna (in Oil)", 1.02, 120.0, 198.0, 29.1, 0.0, 8.2, 0.0),
    "bangus": _F("Bangus (Milkfish, Cooked)", 1.03, 140.0, 190.0, 26.0, 0.0, 9.0, 0.0),
    "tilapia": _F("Cooked Tilapia", 1.03, 140.0, 128.0, 26.2, 0.0, 2.7, 0.0),
    "galunggong": _F("Fried Galunggong (Mackerel Scad)", 0.96, 100.0, 195.0, 24.0, 0.5, 10.5, 0.0, False),
    "sardines": _F("Canned Sardines (Tomato Sauce)", 1.04, 100.0, 165.0, 18.0, 3.0, 9.0, 0.4, False),
    "shrimp": _F("Cooked Shrimp", 0.98, 100.0, 99.0, 24.0, 0.2, 0.3, 0.0),
    "squid": _F("Cooked Squid", 1.02, 100.0, 92.0, 15.6, 3.1, 1.4, 0.0),
    "crab": _F("Cooked Crab Meat", 0.92, 100.0, 97.0, 19.4, 0.0, 1.5, 0.0),
    "mackerel": _F("Cooked Mackerel", 1.03, 120.0, 262.0, 23.9, 0.0, 17.8, 0.0),
    "cod": _F("Cooked Cod", 1.02, 140.0, 105.0, 22.8, 0.0, 0.9, 0.0),

    # --- Filipino Home-Cooked Dishes ---
    "chicken adobo": _F("Chicken Adobo", 0.96, 180.0, 188.0, 22.0, 3.5, 9.5, 0.2, False),
    "pork adobo": _F("Pork Adobo", 0.95, 180.0, 290.0, 18.0, 3.0, 22.5, 0.2, False),
    "sinigang": _F("Sinigang na Baboy", 0.98, 300.0, 92.0, 6.5, 4.5, 5.2, 1.2, False),
    "sinigang na hipon": _F("Sinigang na Hipon", 0.99, 300.0, 48.0, 6.0, 3.5, 0.8, 1.0, False),
    "sinigang na bangus": _F("Sinigang na Bangus", 0.99, 300.0, 72.0, 7.8, 3.2, 3.0, 0.9, False),
    "tinola": _F("Chicken Tinola", 0.99, 300.0, 76.0, 8.8, 3.0, 3.1, 0.9, False),
    "nilaga": _F("Beef Nilaga", 0.99, 320.0, 88.0, 8.2, 5.0, 3.8, 1.0, False),
    "kare kare": _F("Kare-Kare", 0.96, 220.0, 195.0, 12.0, 8.0, 13.0, 2.0, False),
    "sisig": _F("Pork Sisig", 0.92, 150.0, 325.0, 17.5, 4.0, 26.5, 0.5, False),
    "tocino": _F("Pork Tocino (Cooked)", 0.98, 100.0, 275.0, 15.0, 18.0, 15.5, 0.0, False),
    "longganisa": _F("Longganisa (Cooked)", 0.96, 85.0, 315.0, 14.0, 10.0, 24.5, 0.0, False),
    "beef tapa": _F("Beef Tapa (Cooked)", 1.02, 100.0, 238.0, 26.0, 5.0, 12.5, 0.0, False),
    "lumpia": _F("Lumpiang Shanghai", 0.78, 100.0, 285.0, 11.5, 22.0, 17.0, 1.5, False),
    "lumpiang togue": _F("Lumpiang Togue", 0.72, 100.0, 210.0, 5.5, 24.0, 10.0, 3.0, False),
    "bistek": _F("Bistek Tagalog", 0.98, 160.0, 185.0, 20.0, 4.5, 9.5, 0.6, False),
    "menudo": _F("Pork Menudo", 0.96, 200.0, 178.0, 12.5, 9.0, 10.2, 1.6, False),
    "afritada": _F("Chicken Afritada", 0.96, 200.0, 152.0, 14.0, 8.5, 6.8, 1.5, False),
    "caldereta": _F("Beef Caldereta", 0.96, 200.0, 205.0, 14.5, 8.0, 12.8, 1.5, False),
    "pinakbet": _F("Pinakbet", 0.78, 180.0, 78.0, 4.5, 6.5, 3.8, 2.5, False),
    "laing": _F("Laing", 0.92, 150.0, 165.0, 4.0, 8.0, 13.0, 3.0, False),
    "taho": _F("Taho (Soft Tofu + Arnibal)", 1.04, 220.0, 92.0, 3.8, 16.5, 1.5, 0.4, False),
    "turon": _F("Turon (Banana Lumpia)", 0.75, 90.0, 255.0, 2.2, 42.0, 8.8, 2.2, False),
    "banana cue": _F("Banana Cue", 0.88, 110.0, 215.0, 1.2, 42.0, 4.8, 2.5, False),
    "chicharon": _F("Chicharon", 0.25, 40.0, 544.0, 61.0, 0.0, 31.0, 0.0, False),

    # --- Vegetables ---
    "broccoli": _F("Steamed Broccoli", 0.55, 91.0, 35.0, 2.4, 7.2, 0.4, 3.3),
    "cauliflower": _F("Steamed Cauliflower", 0.52, 100.0, 23.0, 1.8, 4.1, 0.5, 2.3),
    "spinach": _F("Cooked Spinach", 0.65, 90.0, 23.0, 3.0, 3.8, 0.3, 2.4),
    "kangkong": _F("Water Spinach (Kangkong)", 0.55, 100.0, 19.0, 2.6, 3.1, 0.2, 2.1),
    "cabbage": _F("Raw Cabbage", 0.36, 89.0, 25.0, 1.3, 5.8, 0.1, 2.5),
    "lettuce": _F("Romaine Lettuce", 0.20, 60.0, 17.0, 1.2, 3.3, 0.3, 2.1),
    "salad": _F("Garden Salad (No Dressing)", 0.26, 120.0, 22.0, 1.5, 4.0, 0.3, 2.0, False),
    "carrot": _F("Carrot", 0.64, 61.0, 41.0, 0.9, 9.6, 0.2, 2.8),
    "tomato": _F("Tomato", 0.95, 123.0, 18.0, 0.9, 3.9, 0.2, 1.2),
    "cucumber": _F("Cucumber", 0.95, 100.0, 15.0, 0.7, 3.6, 0.1, 0.5),
    "eggplant": _F("Cooked Eggplant (Talong)", 0.68, 100.0, 35.0, 0.8, 8.7, 0.2, 2.5),
    "okra": _F("Boiled Okra", 0.62, 100.0, 22.0, 1.9, 4.5, 0.2, 2.5),
    "ampalaya": _F("Ampalaya (Bitter Gourd)", 0.65, 100.0, 19.0, 0.8, 4.3, 0.2, 2.0),
    "sitaw": _F("String Beans (Sitaw)", 0.60, 100.0, 47.0, 2.8, 8.4, 0.4, 2.8),
    "green beans": _F("Cooked Green Beans", 0.58, 100.0, 35.0, 1.9, 7.9, 0.3, 3.2),
    "bell pepper": _F("Bell Pepper", 0.52, 119.0, 31.0, 1.0, 6.0, 0.3, 2.1),
    "onion": _F("Onion", 0.72, 70.0, 40.0, 1.1, 9.3, 0.1, 1.7),
    "garlic": _F("Garlic", 0.90, 9.0, 149.0, 6.4, 33.1, 0.5, 2.1),
    "mushroom": _F("Cooked Mushrooms", 0.62, 80.0, 28.0, 2.2, 5.3, 0.5, 2.2),
    "zucchini": _F("Cooked Zucchini", 0.72, 120.0, 17.0, 1.2, 3.1, 0.3, 1.0),
    "pumpkin": _F("Boiled Squash (Kalabasa)", 0.82, 120.0, 26.0, 1.0, 6.5, 0.1, 0.5),
    "pechay": _F("Bok Choy / Pechay", 0.42, 100.0, 13.0, 1.5, 2.2, 0.2, 1.0),
    "kimchi": _F("Kimchi", 0.85, 80.0, 15.0, 1.1, 2.4, 0.5, 1.6, False),

    # --- Legumes, Tofu & Nuts ---
    "tofu": _F("Firm Tofu", 1.02, 120.0, 144.0, 17.3, 2.8, 8.7, 2.3),
    "silken tofu": _F("Silken Tofu", 1.04, 150.0, 55.0, 4.8, 2.0, 2.7, 0.3),
    "edamame": _F("Shelled Edamame", 0.68, 100.0, 121.0, 11.9, 8.9, 5.2, 5.2),
    "lentils": _F("Cooked Lentils", 0.85, 150.0, 116.0, 9.0, 20.1, 0.4, 7.9),
    "chickpeas": _F("Cooked Chickpeas", 0.82, 150.0, 164.0, 8.9, 27.4, 2.6, 7.6),
    "black beans": _F("Cooked Black Beans", 0.84, 150.0, 132.0, 8.9, 23.7, 0.5, 8.7),
    "mung beans": _F("Cooked Mung Beans (Munggo)", 0.86, 180.0, 105.0, 7.0, 19.2, 0.4, 7.6),
    "peanuts": _F("Roasted Peanuts", 0.62, 28.0, 567.0, 25.8, 16.1, 49.2, 8.5),
    "almonds": _F("Almonds", 0.60, 28.0, 579.0, 21.2, 21.6, 49.9, 12.5),
    "walnuts": _F("Walnuts", 0.52, 28.0, 654.0, 15.2, 13.7, 65.2, 6.7),
    "cashews": _F("Cashews", 0.58, 28.0, 553.0, 18.2, 30.2, 43.9, 3.3),
    "peanut butter": _F("Peanut Butter", 1.09, 32.0, 588.0, 25.1, 20.0, 50.4, 6.0),
    "chia seeds": _F("Chia Seeds", 0.72, 28.0, 486.0, 16.5, 42.1, 30.7, 34.4),

    # --- Dairy & Beverages ---
    "milkfish": _F("Fried Milkfish (Bangus)", 0.92, 140.0, 210.0, 22.0, 2.0, 12.5, 0.0, False),
    "milk": _F("Whole Milk", 1.03, 240.0, 61.0, 3.2, 4.8, 3.3, 0.0),
    "skim milk": _F("Nonfat Skim Milk", 1.04, 240.0, 34.0, 3.4, 5.0, 0.1, 0.0),
    "soy milk": _F("Unsweetened Soy Milk", 1.02, 240.0, 33.0, 2.8, 1.8, 1.8, 0.6),
    "almond milk": _F("Unsweetened Almond Milk", 1.01, 240.0, 15.0, 0.6, 0.6, 1.2, 0.2),
    "greek yogurt": _F("Plain Greek Yogurt", 1.04, 150.0, 73.0, 10.0, 3.9, 1.9, 0.0),
    "yogurt": _F("Plain Yogurt", 1.04, 150.0, 61.0, 3.5, 4.7, 3.3, 0.0),
    "cheddar cheese": _F("Cheddar Cheese", 1.04, 28.0, 403.0, 24.9, 1.3, 33.1, 0.0),
    "mozzarella": _F("Mozzarella Cheese", 1.02, 28.0, 280.0, 27.5, 3.1, 17.1, 0.0),
    "cottage cheese": _F("Cottage Cheese", 1.02, 113.0, 98.0, 11.1, 3.4, 4.3, 0.0),
    "butter": _F("Butter", 0.91, 14.0, 717.0, 0.9, 0.1, 81.1, 0.0),
    "ice cream": _F("Vanilla Ice Cream", 0.56, 66.0, 207.0, 3.5, 23.6, 11.0, 0.7, False),
    "orange juice": _F("Orange Juice", 1.04, 240.0, 45.0, 0.7, 10.4, 0.2, 0.2),
    "apple juice": _F("Apple Juice", 1.04, 240.0, 46.0, 0.1, 11.3, 0.1, 0.2),
    "coffee": _F("Black Coffee", 1.00, 240.0, 2.0, 0.1, 0.0, 0.0, 0.0),
    "green tea": _F("Unsweetened Green Tea", 1.00, 240.0, 1.0, 0.0, 0.0, 0.0, 0.0),
    "whey protein": _F("Whey Protein Powder", 0.45, 30.0, 400.0, 80.0, 10.0, 5.0, 0.0, False),

    # --- Oils, Sauces & Condiments ---
    "olive oil": _F("Olive Oil", 0.92, 14.0, 884.0, 0.0, 0.0, 100.0, 0.0),
    "cooking oil": _F("Vegetable Cooking Oil", 0.92, 14.0, 884.0, 0.0, 0.0, 100.0, 0.0),
    "honey": _F("Honey", 1.42, 21.0, 304.0, 0.3, 82.4, 0.0, 0.2),
    "sugar": _F("White Sugar", 0.85, 12.0, 387.0, 0.0, 100.0, 0.0, 0.0),
    "soy sauce": _F("Soy Sauce", 1.18, 15.0, 53.0, 8.1, 4.9, 0.6, 0.8),
    "fish sauce": _F("Fish Sauce (Patis)", 1.20, 15.0, 35.0, 5.1, 3.6, 0.0, 0.0),
    "ketchup": _F("Tomato Ketchup", 1.15, 17.0, 101.0, 1.0, 27.4, 0.1, 0.3),
    "mayonnaise": _F("Mayonnaise", 0.95, 14.0, 680.0, 1.0, 0.6, 75.0, 0.0),
    "vinegar": _F("Vinegar", 1.01, 15.0, 18.0, 0.0, 0.0, 0.0, 0.0),
    "dark chocolate": _F("Dark Chocolate (70%)", 1.10, 28.0, 598.0, 7.8, 45.9, 42.6, 10.9, False),

    # --- Generic Fallback ---
    "mixed meal": _F("Plated Mixed Meal", 0.88, 300.0, 145.0, 11.0, 16.0, 4.2, 2.0, False),
}

# Negative modifier guards: if the query contains one of these tokens and the candidate DB entry
# does NOT, reject matching the plain base food (e.g. "apple pie" must NOT match "apple").
NEGATIVE_MODIFIERS = frozenset({
    "pie",
    "juice",
    "soup",
    "fried",
    "chips",
    "dried",
    "powder",
    "cake",
    "pudding",
    "candied",
    "shake",
    "smoothie",
    "jam",
    "jelly",
    "sauce",
    "crisp",
    "tart",
    "fritter",
    "syrup",
    "butter",
    "oil",
    "cream",
    "candy",
    "bar",
    "cookie",
    "muffin",
    "bread",
    "salad",
    "stew",
    "curry",
    "coconut",
})

FOOD_SYNONYMS: dict[str, str] = {
    "bangus": "milkfish",
    "fried milkfish": "milkfish",
    "daing na bangus": "milkfish",
    "white rice": "cooked rice",
    "steamed rice": "cooked rice",
    "steamed white rice": "cooked rice",
    "plain rice": "cooked rice",
    "jasmine rice": "cooked rice",
    "basmati rice": "cooked rice",
    "rice": "cooked rice",
    "kanin": "cooked rice",
    "sinangag": "garlic rice",
    "hard boiled egg": "boiled egg",
    "soft boiled egg": "boiled egg",
    "itlog": "boiled egg",
    "grilled chicken": "chicken breast",
    "roasted chicken breast": "chicken breast",
    "chicken adobo with sauce": "chicken adobo",
    "milkfish": "bangus",
    "bitter gourd": "ampalaya",
    "munggo": "mung beans",
    "kalabasa": "pumpkin",
    "talong": "eggplant",
    "kangkong leaves": "kangkong",
    "oatmeal cooked": "oatmeal",
    "rolled oats": "oats",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _is_known_whole_food(food_label: str) -> bool:
    """Return True if food_label matches a specific curated entry (excluding generic mixed meal)."""
    ref = get_food_reference(food_label)
    return ref.label != FOOD_DATABASE["mixed meal"].label


# Precompute token sets & IDF weights once at import
_DB_TOKEN_SETS: dict[str, set[str]] = {}
_DOC_FREQ: dict[str, int] = {}
for _k, _ref in FOOD_DATABASE.items():
    if _k == "mixed meal":
        continue
    _toks = set(_tokenize(_k))
    _DB_TOKEN_SETS[_k] = _toks
    for _t in _toks:
        _DOC_FREQ[_t] = _DOC_FREQ.get(_t, 0) + 1
_NUM_DOCS = max(1, len(_DB_TOKEN_SETS))


def _idf(token: str) -> float:
    df = _DOC_FREQ.get(token, 0)
    return math.log((_NUM_DOCS + 1.0) / (df + 0.5)) + 1.0


def get_food_reference_match(food_label: str) -> tuple[FoodReference, float, bool]:
    """Return (reference, score 0..1, is_confident_single_ingredient)."""
    key = (food_label or "").strip().lower()
    if not key:
        return FOOD_DATABASE["mixed meal"], 0.0, False

    if key in FOOD_DATABASE:
        ref = FOOD_DATABASE[key]
        return ref, 1.0, ref.is_single_ingredient
    if key in FOOD_SYNONYMS:
        ref = FOOD_DATABASE[FOOD_SYNONYMS[key]]
        return ref, 0.99, ref.is_single_ingredient

    for ref in FOOD_DATABASE.values():
        if ref.label.lower() == key:
            return ref, 0.98, ref.is_single_ingredient

    q_tokens = set(_tokenize(key))
    if not q_tokens:
        return FOOD_DATABASE["mixed meal"], 0.0, False

    best_key: Optional[str] = None
    best_score = 0.0
    best_precision = 0.0
    q_idf_total = sum(_idf(t) for t in q_tokens) or 1.0

    for db_key, db_tokens in _DB_TOKEN_SETS.items():
        if not db_tokens:
            continue
        # Negative modifier guard: e.g. "apple pie" cannot match "apple"
        unmatched_q = q_tokens - db_tokens
        if any(m in NEGATIVE_MODIFIERS for m in unmatched_q):
            continue

        # Also block if DB entry requires a modifier the query doesn't have (e.g. "orange" vs "orange juice")
        unmatched_db = db_tokens - q_tokens
        if any(m in NEGATIVE_MODIFIERS for m in unmatched_db):
            continue

        overlap = q_tokens & db_tokens
        if not overlap:
            continue

        overlap_idf = sum(_idf(t) for t in overlap)
        db_idf_total = sum(_idf(t) for t in db_tokens) or 1.0
        recall_db = overlap_idf / db_idf_total
        precision_q = overlap_idf / q_idf_total

        # Require all DB key tokens to match OR strong BM25-like harmonic score
        if db_tokens.issubset(q_tokens):
            score = 0.72 + 0.28 * precision_q
        else:
            denom = recall_db + precision_q
            f1 = (2.0 * recall_db * precision_q / denom) if denom > 0 else 0.0
            score = f1 * 0.9

        if score > best_score:
            best_score = score
            best_precision = precision_q
            best_key = db_key

    if best_key is not None and best_score >= 0.65:
        ref = FOOD_DATABASE[best_key]
        confident = best_score >= 0.78 and best_precision >= 0.55 and ref.is_single_ingredient
        return ref, round(best_score, 3), confident

    # Safe rice fallback when no negative modifier is present
    if "rice" in q_tokens and not (q_tokens & (NEGATIVE_MODIFIERS | {"fried"})):
        ref = FOOD_DATABASE["cooked rice"]
        return ref, 0.75, True

    return FOOD_DATABASE["mixed meal"], 0.0, False


def get_food_reference(food_label: str) -> FoodReference:
    ref, _, _ = get_food_reference_match(food_label)
    return ref


def calculate_macros_from_weight(
    food_label: str,
    weight_g: float,
    usda_override: Optional[dict[str, float]] = None,
) -> tuple[MacroBreakdown, str]:
    """Compute calories & macros for a given weight in grams."""
    scale = max(weight_g, 0.0) / 100.0
    if usda_override:
        macros = MacroBreakdown(
            calories_kcal=round(usda_override.get("calories", 0.0) * scale, 1),
            protein_g=round(usda_override.get("protein", 0.0) * scale, 1),
            carbs_g=round(usda_override.get("carbs", 0.0) * scale, 1),
            fat_g=round(usda_override.get("fat", 0.0) * scale, 1),
            fiber_g=round(usda_override.get("fiber", 0.0) * scale, 1),
        )
        return macros, "USDA FoodData Central"

    ref = get_food_reference(food_label)
    macros = MacroBreakdown(
        calories_kcal=round(ref.kcal_per_100g * scale, 1),
        protein_g=round(ref.protein_per_100g * scale, 1),
        carbs_g=round(ref.carbs_per_100g * scale, 1),
        fat_g=round(ref.fat_per_100g * scale, 1),
        fiber_g=round(ref.fiber_per_100g * scale, 1),
    )
    return macros, "Local USDA Reference Table"


EXCLUDED_USDA_TERMS = ("dehydrated", "powder", "dried", "chips", "candied", "freeze-dried")


async def fetch_usda_per_100g(food_label: str) -> Optional[dict[str, float]]:
    """Cached async lookup against USDA FoodData Central (avoids dehydrated/powder mismatches)."""
    key = food_label.strip().lower()
    if not key:
        return None
    if key in FOOD_DATABASE:
        return None
    for ref in FOOD_DATABASE.values():
        if ref.label.lower() == key:
            return None

    cached = cache_get_usda(key)
    if cached is not None:
        return cached

    if not settings.usda_api_key:
        return None
    url = "https://api.nal.usda.gov/fdc/v1/foods/search"
    params = {
        "api_key": settings.usda_api_key,
        "query": food_label,
        "pageSize": 5,
        "dataType": "Foundation,SR Legacy",
    }
    try:
        client = get_http_client()
        resp = await client.get(url, params=params, timeout=5.0)
        if resp.status_code != 200:
            return None
        foods = resp.json().get("foods") or []
        if not foods:
            return None

        query_lower = food_label.lower()
        chosen = None
        for candidate in foods:
            desc = (candidate.get("description") or "").lower()
            if any(term in desc and term not in query_lower for term in EXCLUDED_USDA_TERMS):
                continue
            chosen = candidate
            break
        if chosen is None:
            chosen = foods[0]

        nutrients = chosen.get("foodNutrients", [])
        result = {"calories": 0.0, "protein": 0.0, "carbs": 0.0, "fat": 0.0, "fiber": 0.0}
        for item in nutrients:
            name = (item.get("nutrientName") or "").lower()
            val = float(item.get("value") or 0.0)
            unit = (item.get("unitName") or "").lower()
            if "energy" in name and unit == "kcal":
                result["calories"] = val
            elif name == "protein":
                result["protein"] = val
            elif "carbohydrate" in name:
                result["carbs"] = val
            elif "total lipid" in name:
                result["fat"] = val
            elif "fiber, total dietary" in name:
                result["fiber"] = val
        if result["calories"] > 0:
            cache_set_usda(key, result)
            return result
        return None
    except Exception:
        return None

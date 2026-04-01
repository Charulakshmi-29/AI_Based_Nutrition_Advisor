"""
weight_advisor.py
Weight Management Advisory System

Provides:
  - BMI-based goal recommendation (lose / gain / maintain)
  - Safe TDEE-based calorie planning
  - 7-day Indian food meal plans for each goal
  - Foods to prioritise and foods to limit
  - Disease-aware safety guidelines
  - Weekly motivational tips
"""

from recommender import (
    compute_bmi, bmi_category,
    ACTIVITY_MULTIPLIERS, ACTIVITY_PROTEIN_PER_KG,
)

# ── Constants ──────────────────────────────────────────────────────────────────
GOAL_LOSE     = "Lose Weight"
GOAL_GAIN     = "Gain Weight"
GOAL_MAINTAIN = "Maintain Weight"

SAFE_WEEKLY_LOSS_KG = 0.50   # 500 kcal/day deficit
SAFE_WEEKLY_GAIN_KG = 0.35   # 350 kcal/day surplus
KCAL_PER_KG         = 7700   # rough energy equivalent of 1 kg body tissue

MIN_KCAL_FEMALE = 1200
MIN_KCAL_MALE   = 1500

# Diet preferences
DIET_PREFERENCES = ["Vegetarian", "Eggetarian", "Non-Vegetarian"]

# Non-veg food names  (used to tag & substitute)
_MEAT_FISH = {
    "Egg (boiled)",
    "Fish (Rohu/Pomfret)", "Fish (Pomfret/Rohu)",
    "Chicken (cooked)", "Chicken (grilled/lean)",
    "Chicken Curry", "Chicken Curry (lean)",
    "Chicken/Soya",
}
_EGG_ONLY   = {"Egg (boiled)"}
_MEAT_ONLY  = _MEAT_FISH - _EGG_ONLY

# Substitutes: meat/fish  →  vegetarian alternative
_SUB_VEG = {
    "Egg (boiled)":           ("Paneer (small cube)",    "50 g",          133, "Protein + calcium — great egg replacement"),
    "Fish (Rohu/Pomfret)":    ("Soya Chunks Curry",      "150 g cooked",  150, "Highest plant-based protein source"),
    "Fish (Pomfret/Rohu)":    ("Soya Chunks Curry",      "200 g cooked",  200, "Best veg protein for muscle recovery"),
    "Chicken (cooked)":       ("Paneer + Soya Chunks",   "100 g + 80 g",  330, "Complete veg protein combo"),
    "Chicken (grilled/lean)": ("Rajma Curry",            "150 g cooked",  191, "Protein + iron + fiber — ideal replacement"),
    "Chicken Curry":          ("Dal Makhani",            "200 g",         280, "Rich, hearty plant-based alternative"),
    "Chicken Curry (lean)":   ("Dal Makhani",            "150 g",         210, "Hearty lentil alternative"),
    "Chicken/Soya":           ("Soya Chunks",            "150 g cooked",  150, "Full veg protein"),
}

# Substitutes: meat/fish  →  eggs  (for eggetarian)
_SUB_EGG = {
    "Fish (Rohu/Pomfret)":    ("Egg (boiled)",           "2 (100 g)",     155, "Complete protein — good omega-3 eggs"),
    "Fish (Pomfret/Rohu)":    ("Egg (boiled)",           "3 (150 g)",     233, "High-quality complete protein"),
    "Chicken (cooked)":       ("Egg (boiled)",           "3 (150 g)",     233, "Complete high-quality protein"),
    "Chicken (grilled/lean)": ("Egg (boiled)",           "2 (100 g)",     155, "Lean protein"),
    "Chicken Curry":          ("Egg Bhurji + Paneer",    "2 eggs + 80 g", 320, "Rich egg-paneer combo"),
    "Chicken Curry (lean)":   ("Egg (boiled)",           "2 (100 g)",     155, "Good protein"),
    "Chicken/Soya":           ("Egg (boiled) + Soya",    "1 egg + 100 g", 205, "Egg + plant protein combo"),
}

# ── 7-Day LOSS meal plan (~1400-1650 kcal / day) ──────────────────────────────
MEAL_PLAN_LOSS = {
    "Monday": {
        "Breakfast": [
            ("Oats (cooked)", "150 g",  165, "Cook with water, add sliced banana"),
            ("Banana",        "80 g",    71,  "Natural sweetness, no added sugar"),
            ("Green Tea",     "1 cup",    2,  "No sugar or honey"),
        ],
        "Lunch": [
            ("Moong Dal",        "200 g cooked", 210, "High-protein, light on stomach"),
            ("Brown Rice",       "100 g cooked", 130, "Swap for white rice"),
            ("Cucumber + Tomato Salad", "100 g", 20, "Squeeze lemon for Vitamin C"),
            ("Curd (low-fat)",   "100 g",        59,  "Probiotic benefit"),
        ],
        "Snack": [
            ("Almonds",  "20 g (≈ 12 pieces)", 116, "Pre-measure — don't eat from the bag"),
            ("Guava",    "100 g",               68,  "High-fiber satiety fruit"),
        ],
        "Dinner": [
            ("Whole Wheat Chapati", "2 (≈ 80 g)", 238, "No butter or ghee"),
            ("Palak Paneer",        "120 g",       252, "Limit paneer to ~40 g"),
        ],
        "approx_kcal": 1331,
        "tip": "Take a 15-min walk after dinner — it improves digestion and burns extra calories 🚶",
    },
    "Tuesday": {
        "Breakfast": [
            ("Idli",             "3 pieces (150 g)", 87,  "Steam-cooked, zero oil"),
            ("Sambar",           "100 g",             46,  "Dal + vegetable combo"),
            ("Green Coconut Chutney", "25 g",         45,  "Small serving"),
        ],
        "Lunch": [
            ("Rajma",       "150 g cooked", 191, "Rich in protein and iron"),
            ("Rice (cooked)", "80 g",       104, "Keep portion small"),
            ("Buttermilk",  "200 ml",        40,  "Add jeera and no salt"),
        ],
        "Snack": [
            ("Apple",           "150 g", 78,  "Eat with skin for extra fiber"),
            ("Roasted Peanuts", "15 g",  85,  "Unsalted"),
        ],
        "Dinner": [
            ("Dosa (plain)",         "1 large (80 g)", 134, "No ghee on top"),
            ("Sambar",               "150 g",           69,  "Extra vegetables"),
            ("Mixed Vegetable Curry","100 g",            80,  "Minimal oil"),
        ],
        "approx_kcal": 959,
        "tip": "Drink a glass of warm lemon water first thing every morning 🍋",
    },
    "Wednesday": {
        "Breakfast": [
            ("Poha (cooked)",  "150 g", 165, "Add chopped veggies; no extra oil"),
            ("Amla Juice",     "30 ml diluted", 13, "Tremendous Vitamin C source"),
            ("Egg (boiled)",   "1 (50 g)", 78, "Optional protein boost"),
        ],
        "Lunch": [
            ("Chana Dal",         "150 g cooked", 246, "Add lemon squeeze when serving"),
            ("Whole Wheat Chapati","2 (80 g)",    238, ""),
            ("Spinach Sabzi",     "100 g",         23, "Light sauté, minimal oil"),
        ],
        "Snack": [
            ("Curd",  "150 g", 89, "Plain, unsweetened"),
            ("Dates", "2 pieces (20 g)", 55, "Natural energy — 2 max"),
        ],
        "Dinner": [
            ("Upma",         "150 g cooked", 240, "Add vegetables and ½ tsp ghee only"),
            ("Broccoli sabzi","100 g",         34, "Steam or lightly sauté"),
            ("Buttermilk",   "200 ml",         40, "Probiotic night drink"),
        ],
        "approx_kcal": 1221,
        "tip": "Avoid eating after 8 PM — overnight mini-fasting helps fat burning 🌙",
    },
    "Thursday": {
        "Breakfast": [
            ("Egg (boiled)",       "2 (100 g)",  155, "High protein, keeps you full 4+ hours"),
            ("Whole Wheat Toast",  "1 slice (40 g)", 99, "No butter"),
            ("Tomato + Cucumber",  "100 g",       15, "Fresh, crisp, zero guilt"),
        ],
        "Lunch": [
            ("Fish (Rohu/Pomfret)", "150 g grilled", 219, "Baked or grilled — NOT fried"),
            ("Brown Rice",          "80 g",           104, ""),
            ("Aloo Gobi",           "100 g",           95, "Minimal oil"),
            ("Curd",                "100 g",           59, ""),
        ],
        "Snack": [
            ("Orange",  "100 g", 47, "Vitamin C: iron-absorption booster"),
            ("Almonds", "15 g",  87, ""),
        ],
        "Dinner": [
            ("Dal (Masoor/Toor)", "200 g cooked", 232, ""),
            ("Whole Wheat Chapati","2 (80 g)",    238, ""),
            ("Beetroot Salad",    "100 g",         43, "Grated, with lemon"),
        ],
        "approx_kcal": 1393,
        "tip": "Thursday is weigh-in day — record your weight first thing in the morning 📊",
    },
    "Friday": {
        "Breakfast": [
            ("Upma",  "150 g cooked", 240, "Add peas, carrots, minimal ghee"),
            ("Curd",  "100 g",         59, "Probiotic morning start"),
        ],
        "Lunch": [
            ("Palak Paneer",    "150 g", 315, "Watch paneer quantity (~50 g)"),
            ("Whole Wheat Chapati","1 (40 g)", 119, ""),
            ("Moong Dal",       "100 g cooked", 105, ""),
        ],
        "Snack": [
            ("Banana",    "80 g",  71, "Pre- or post-workout"),
            ("Curd",      "100 g", 59, ""),
        ],
        "Dinner": [
            ("Soya Chunks Curry", "100 g cooked", 100, "Best plant-based protein"),
            ("Brown Rice",        "80 g",          104, ""),
            ("Spinach Salad",     "80 g",            18, "Raw leaves with lemon"),
        ],
        "approx_kcal": 1190,
        "tip": "Try a 20-min yoga session before dinner — reduces cortisol and stress-eating 🧘",
    },
    "Saturday": {
        "Breakfast": [
            ("Idli",         "3 pieces (150 g)", 87,  ""),
            ("Egg (boiled)", "1 (50 g)",          78,  "Extra protein"),
            ("Sambar",       "100 g",              46,  ""),
        ],
        "Lunch": [
            ("Chicken (grilled/lean)","150 g",     219, "Grilled, no heavy masala gravy"),
            ("Whole Wheat Chapati",  "1 (40 g)",   119, ""),
            ("Mixed Vegetable Curry","100 g",        80, ""),
            ("Curd Raita",           "100 g",        59, ""),
        ],
        "Snack": [
            ("Guava",          "150 g", 102, "High fiber – good satiety"),
            ("Roasted Chana",  "30 g",  100, "Traditional low-cal snack"),
        ],
        "Dinner": [
            ("Dal",              "200 g cooked", 232, ""),
            ("Whole Wheat Chapati","2 (80 g)",   238, ""),
            ("Aloo Gobi",        "100 g",          95, ""),
        ],
        "approx_kcal": 1455,
        "tip": "Weekend batch-cook: prepare a big pot of dal + brown rice for the week ahead 🍳",
    },
    "Sunday": {
        "Breakfast": [
            ("Oats Porridge",  "200 g cooked", 220, "Top with apple + cinnamon; no sugar"),
            ("Low-fat Milk",   "150 ml",        56,  "Mix into oats or serve aside"),
        ],
        "Lunch": [
            ("Rajma",           "200 g cooked", 254, ""),
            ("Brown Rice",      "100 g",         130, ""),
            ("Cucumber Raita",  "100 g",          30, ""),
        ],
        "Snack": [
            ("Peanuts (roasted)","25 g",  142, "Unsalted"),
            ("Apple",            "100 g",  52, ""),
        ],
        "Dinner": [
            ("Moong Dal Khichdi","200 g cooked", 230, "Light, easy, nourishing"),
            ("Curd",             "100 g",          59, ""),
        ],
        "approx_kcal": 1173,
        "tip": "Sunday planning: portion your nuts and snacks into small bags for the whole week 🥗",
    },
}

# ── 7-Day GAIN meal plan (~2400-2800 kcal / day) ──────────────────────────────
MEAL_PLAN_GAIN = {
    "Monday": {
        "Breakfast": [
            ("Oats (cooked in full-fat milk)", "200 g", 300, "Milk adds protein + calories"),
            ("Banana",         "2 medium (160 g)", 142, "Energy-dense morning start"),
            ("Peanuts (roasted)","30 g",           170, "Healthy calorie boost"),
            ("Full-fat Milk",   "250 ml",           153, ""),
        ],
        "Lunch": [
            ("Rice (cooked)",          "200 g", 260, "Larger portion than usual"),
            ("Rajma Curry",            "200 g", 254, "Protein + complex carbs"),
            ("Paneer Bhurji",          "100 g", 265, "Extra protein and healthy fat"),
            ("Whole Wheat Chapati",    "1 (40 g)", 119, "With ½ tsp ghee"),
            ("Curd",                   "150 g",  89, ""),
        ],
        "Snack": [
            ("Almonds",      "30 g",          174, "Calorie-dense healthy fat"),
            ("Dates",        "4 pieces (40 g)", 111, "Iron + natural sugars"),
            ("Banana Shake", "300 ml",         220, "1 banana + 200 ml full-fat milk"),
        ],
        "Dinner": [
            ("Soya Chunks Curry",   "150 g cooked", 150, "Highest plant protein source"),
            ("Rice",                "150 g",         195, ""),
            ("Dal",                 "200 g cooked",  232, ""),
            ("Whole Wheat Chapati", "2 (80 g)",      238, "With ghee"),
        ],
        "approx_kcal": 2672,
        "tip": "Eat every 2.5–3 hours. More frequent meals = better nutrient absorption for muscle building 🕐",
    },
    "Tuesday": {
        "Breakfast": [
            ("Egg (boiled)",      "3 (150 g)",  233, "Complete high-quality protein"),
            ("Whole Wheat Toast", "2 slices (80 g)", 198, ""),
            ("Peanut Butter",     "20 g",        113, "Natural — no added sugar variety"),
            ("Banana",            "1 (80 g)",     71, ""),
            ("Full-fat Milk",     "200 ml",       122, ""),
        ],
        "Lunch": [
            ("Chicken (cooked)", "200 g", 478, "Grilled or curry — lean protein"),
            ("Rice",             "200 g", 260, ""),
            ("Dal",              "150 g cooked", 174, ""),
            ("Aloo Gobi",        "100 g", 95, ""),
        ],
        "Snack": [
            ("Peanuts (roasted)", "40 g",  227, "Excellent calorie-dense snack"),
            ("Curd",              "200 g", 118, ""),
        ],
        "Dinner": [
            ("Paneer Curry",        "150 g", 398, "Rich in protein and fat"),
            ("Whole Wheat Chapati", "3 (120 g)", 357, "With ghee"),
            ("Dal",                 "150 g cooked", 174, ""),
        ],
        "approx_kcal": 2839,
        "tip": "After dinner: warm turmeric milk aids recovery and reduces inflammation 🥛",
    },
    "Wednesday": {
        "Breakfast": [
            ("Poha with Peanuts", "200 g cooked", 333, "Add 20 g peanuts to poha while cooking"),
            ("Banana Milkshake",  "300 ml",        220, "Blend 1 banana + 200 ml full-fat milk"),
        ],
        "Lunch": [
            ("Soya Chunks Curry", "200 g cooked", 200, ""),
            ("Rice",              "200 g",         260, ""),
            ("Aloo Sabzi",        "150 g",         144, "Potato is a good calorie source"),
            ("Rajma",             "100 g cooked",  127, ""),
            ("Chapati",           "1 (40 g) with ghee", 134, ""),
        ],
        "Snack": [
            ("Almonds", "30 g",          174, ""),
            ("Dates",   "4 pieces (40 g)", 111, ""),
            ("Curd",    "150 g",           89, ""),
        ],
        "Dinner": [
            ("Dal Makhani",         "200 g",     280, "Slow-cooked, calorie-rich"),
            ("Whole Wheat Chapati", "3 (120 g)", 357, "With ghee"),
            ("Paneer",              "100 g",      265, ""),
        ],
        "approx_kcal": 2694,
        "tip": "Resistance training 3×/week converts calorie surplus into lean muscle — not fat 💪",
    },
    "Thursday": {
        "Breakfast": [
            ("Dosa",             "2 large (160 g)", 269, "With coconut chutney"),
            ("Coconut Chutney",  "50 g",             75, "Good-quality fat"),
            ("Sambar",           "150 g",             69, ""),
            ("Egg (boiled)",     "2 (100 g)",        155, "Side protein"),
        ],
        "Lunch": [
            ("Fish (Pomfret/Rohu)", "200 g grilled", 292, "Omega-3 for muscle recovery"),
            ("Rice",                "200 g",           260, ""),
            ("Rajma",               "150 g cooked",    191, ""),
            ("Curd",                "150 g",            89, ""),
        ],
        "Snack": [
            ("Almonds",       "25 g",          145, ""),
            ("Dates",         "3 pieces (30 g)", 83, ""),
            ("Full-fat Milk", "200 ml",         122, ""),
        ],
        "Dinner": [
            ("Palak Paneer",        "200 g",     420, "Double serving for extra protein/fat"),
            ("Whole Wheat Chapati", "3 (120 g)", 357, "With ghee"),
            ("Dal",                 "150 g",     174, ""),
        ],
        "approx_kcal": 2701,
        "tip": "Thursday is weigh-in day — track consistently each week 📊",
    },
    "Friday": {
        "Breakfast": [
            ("Oats (cooked in milk)", "200 g", 300, ""),
            ("Banana",                "2 (160 g)", 142, ""),
            ("Almonds",               "20 g",       116, ""),
            ("Full-fat Milk",         "250 ml",     153, ""),
        ],
        "Lunch": [
            ("Chicken Curry",       "200 g",     478, ""),
            ("Rice",                "200 g",     260, ""),
            ("Dal",                 "150 g cooked", 174, ""),
            ("Whole Wheat Chapati", "1 (40 g)",  119, ""),
        ],
        "Snack": [
            ("Peanut Chikki",   "40 g", 170, "Traditional calorie-dense snack"),
            ("Banana",          "1 (80 g)", 71, ""),
            ("Full-fat Milk",   "200 ml",   122, ""),
        ],
        "Dinner": [
            ("Soya Chunks Curry",   "200 g cooked", 200, ""),
            ("Rice",                "200 g",         260, ""),
            ("Whole Wheat Chapati", "2 (80 g)",      238, "With ghee"),
            ("Palak Dal",           "150 g",          200, "Spinach + lentils combined"),
        ],
        "approx_kcal": 2703,
        "tip": "Rest day from heavy training — eat all meals as usual to fuel recovery 🛌",
    },
    "Saturday": {
        "Breakfast": [
            ("Idli",            "5 pieces (250 g)", 145, ""),
            ("Peanut Chutney",  "50 g",             150, "Higher-calorie chutney"),
            ("Sambar",          "150 g",              69, ""),
            ("Egg (boiled)",    "2 (100 g)",         155, ""),
        ],
        "Lunch": [
            ("Rajma",           "250 g cooked", 318, "Large serving"),
            ("Rice",            "250 g",         325, "Bigger weekend portion"),
            ("Aloo Gobi",       "150 g",         143, ""),
            ("Curd",            "150 g",          89, ""),
        ],
        "Snack": [
            ("Almonds",  "30 g",           174, ""),
            ("Dates",    "4 pieces (40 g)", 111, ""),
            ("Curd",     "150 g",           89, ""),
        ],
        "Dinner": [
            ("Paneer Curry",        "200 g",     530, "Rich weekend meal"),
            ("Whole Wheat Chapati", "3 (120 g)", 357, "With ghee"),
            ("Dal",                 "150 g",     174, ""),
        ],
        "approx_kcal": 2829,
        "tip": "Weekend heavy training — maximise nutrition intake around your workout 🏋️",
    },
    "Sunday": {
        "Breakfast": [
            ("Upma with Peanuts", "250 g cooked", 570, "Add 30 g peanuts while cooking"),
            ("Banana",            "1 (80 g)",       71, ""),
            ("Full-fat Milk",     "250 ml",         153, ""),
        ],
        "Lunch": [
            ("Mixed Dal",       "200 g cooked",  240, "Combine multiple dals"),
            ("Rice",            "200 g",          260, ""),
            ("Chicken/Soya",    "150 g cooked",   200, "Your protein preference"),
            ("Aloo Sabzi",      "100 g",            96, ""),
            ("Chapati",         "2 (80 g) with ghee", 283, ""),
        ],
        "Snack": [
            ("Almonds",      "30 g",  174, ""),
            ("Dates",        "3 pieces (30 g)", 83, ""),
            ("Banana Shake", "300 ml",         220, ""),
        ],
        "Dinner": [
            ("Dal Khichdi",  "300 g cooked", 345, "Comfort Sunday dinner"),
            ("Paneer",       "100 g",         265, "Side protein source"),
            ("Curd",         "150 g",          89, ""),
            ("Chapati",      "1 (40 g) with ghee", 134, ""),
        ],
        "approx_kcal": 2883,
        "tip": "Sunday meal prep: cook large batches of dal, rice and portion for the week 🍲",
    },
}

# ── Foods to prioritise / limit by goal & diet ───────────────────────────────
GOAL_FOODS = {
    GOAL_LOSE: {
        "Non-Vegetarian": {
            "prioritise": [
                ("Moong Dal / Masoor Dal",   "High protein, low calorie, very filling"),
                ("Spinach (Palak)",           "Very low calorie, rich in iron & fiber"),
                ("Egg Whites / Boiled Eggs",  "Lean protein with minimal fat"),
                ("Oats",                      "Slow-digesting carbs — keeps you full for hours"),
                ("Curd (low-fat)",            "Probiotic + protein, reduces hunger hormones"),
                ("Broccoli / Cabbage",        "Low calorie, high fiber, high volume"),
                ("Guava / Apple / Orange",    "Low-calorie fruits with high fiber & vitamins"),
                ("Brown Rice",                "More fiber than white rice; lower glycemic index"),
                ("Buttermilk (Chaas)",        "Hydrating, probiotic, almost zero calorie"),
                ("Fish (grilled)",            "Lean protein, omega-3 reduces inflammation"),
                ("Chicken (grilled, boneless)","27 g protein/100 g — best lean non-veg choice"),
            ],
            "limit": [
                ("Fried non-veg (fish fry, chicken pakora)", "10× more calories than grilled versions"),
                ("Refined grains (maida, sooji)",            "Spike blood sugar, stored as fat quickly"),
                ("Fried snacks (puri, samosa, pakoras)",     "Extremely calorie-dense, no satiety"),
                ("Sugary drinks (sodas, packaged juices)",   "Empty calories, spike insulin"),
                ("Full-fat milk sweets (gulab jamun, halwa)","Very high sugar + fat"),
                ("Excess ghee on rotis",                     "> 5 g/day adds up fast"),
                ("Packaged snacks (biscuits, namkeen)",      "High sodium + trans fats"),
            ],
        },
        "Eggetarian": {
            "prioritise": [
                ("Egg Whites / Boiled Eggs",  "Lean protein — the gold standard for fat loss"),
                ("Moong Dal / Masoor Dal",    "High protein, low calorie, very filling"),
                ("Spinach (Palak)",           "Very low calorie, rich in iron & fiber"),
                ("Oats",                      "Slow-digesting carbs — keeps you full for hours"),
                ("Curd (low-fat)",            "Probiotic + protein, reduces hunger hormones"),
                ("Paneer (low-fat, small qty)","Good protein — limit to 50 g/serving for fat loss"),
                ("Broccoli / Cabbage",        "Low calorie, high fiber, high volume"),
                ("Guava / Apple / Orange",    "Low-calorie fruits with high fiber & vitamins"),
                ("Brown Rice",                "More fiber than white rice"),
                ("Buttermilk (Chaas)",        "Hydrating, probiotic, almost zero calorie"),
            ],
            "limit": [
                ("Fried eggs (omelette with excess oil)",    "Adds unnecessary calories"),
                ("Refined grains (maida, sooji, white rice)","Spike blood sugar"),
                ("Fried snacks (puri, samosa)",              "Extremely calorie-dense"),
                ("Sugary drinks",                            "Empty calories"),
                ("Full-fat milk sweets",                     "Very high sugar + fat"),
                ("Packaged snacks",                          "High sodium + trans fats"),
            ],
        },
        "Vegetarian": {
            "prioritise": [
                ("Moong Dal / Masoor Dal",    "High protein, low calorie, very filling"),
                ("Soya Chunks",               "52 g protein/100 g — top veg protein for fat loss"),
                ("Spinach (Palak)",           "Very low calorie, rich in iron & fiber"),
                ("Paneer (small qty, low-fat)","Good protein — limit to 40-50 g for fat loss"),
                ("Oats",                      "Slow-digesting carbs — keeps you full for hours"),
                ("Curd (low-fat)",            "Probiotic + protein, reduces hunger hormones"),
                ("Broccoli / Cabbage",        "Low calorie, high fiber, high volume"),
                ("Guava / Apple / Orange",    "Low-calorie fruits with high fiber & vitamins"),
                ("Brown Rice",                "More fiber than white rice"),
                ("Buttermilk (Chaas)",        "Hydrating, probiotic, almost zero calorie"),
                ("Rajma / Chana Dal",         "Protein + fiber + iron — great plant protein"),
            ],
            "limit": [
                ("Excess paneer (> 100 g/day)",              "High fat — easy to overshoot calories on veg diet"),
                ("Refined grains (maida, sooji, white rice)","Spike blood sugar, stored as fat"),
                ("Fried snacks (puri, samosa, pakoras)",     "Extremely calorie-dense"),
                ("Sugary drinks (sodas, packaged juices)",   "Empty calories"),
                ("Full-fat milk sweets (gulab jamun, halwa)","Very high sugar + fat"),
                ("Excess ghee/butter",                       "> 5 g/day adds up fast"),
                ("Packaged snacks (biscuits, namkeen)",      "High sodium + trans fats"),
            ],
        },
    },
    GOAL_GAIN: {
        "Non-Vegetarian": {
            "prioritise": [
                ("Eggs (whole)",                  "Complete protein + healthy fat in the yolk"),
                ("Chicken (grilled/cooked)",       "27 g protein/100 g — best lean mass builder"),
                ("Fish (Pomfret, Rohu, Tuna)",     "Omega-3 + protein — excellent for muscle recovery"),
                ("Soya Chunks",                   "52 g protein/100 g — top plant backup"),
                ("Paneer",                        "18 g protein + healthy fat — calorie dense"),
                ("Almonds / Peanuts",             "Calorie-dense healthy fats + protein"),
                ("Full-fat Milk & Curd",          "Protein + fat + calcium — easy to add to meals"),
                ("Banana",                        "Fast energy, potassium, easy pre-workout fuel"),
                ("Brown Rice / Whole Wheat Chapati","Complex carbs for sustained energy"),
                ("Rajma / Chana Dal",             "Protein + fiber + iron — great for muscle repair"),
                ("Dates",                         "Natural sugar + iron; excellent calorie booster"),
                ("Ghee (in moderation)",          "Healthy saturated fat — 1–2 tsp/day"),
            ],
            "limit": [
                ("Ultra-processed junk food",  "Adds fat without muscle-building nutrients"),
                ("Excessive sugar / sweets",    "Causes fat gain, not lean muscle"),
                ("Skipping meals",             "Breaks muscle-building anabolic state"),
                ("Alcohol",                    "Inhibits muscle protein synthesis"),
                ("Diet / low-fat versions",    "You need healthy fats and full-calorie foods"),
                ("Cardio-only workouts",       "Add strength training to turn surplus into muscle"),
            ],
        },
        "Eggetarian": {
            "prioritise": [
                ("Eggs (whole)",                  "Complete protein + healthy fat — ideal for muscle gain"),
                ("Soya Chunks",                   "52 g protein/100 g — top plant protein"),
                ("Paneer",                        "18 g protein + healthy fat — calorie dense"),
                ("Almonds / Peanuts",             "Calorie-dense healthy fats + protein"),
                ("Full-fat Milk & Curd",          "Protein + fat + calcium"),
                ("Banana",                        "Fast energy, potassium, easy pre-workout fuel"),
                ("Brown Rice / Whole Wheat Chapati","Complex carbs for sustained energy"),
                ("Rajma / Chana Dal",             "Protein + fiber + iron"),
                ("Dates",                         "Natural sugar + iron; excellent calorie booster"),
                ("Ghee (in moderation)",          "Healthy saturated fat — 1–2 tsp/day"),
            ],
            "limit": [
                ("Ultra-processed junk food",  "Adds fat without muscle-building nutrients"),
                ("Excessive sugar / sweets",    "Causes fat gain, not lean muscle"),
                ("Skipping meals",             "Breaks muscle-building anabolic state"),
                ("Alcohol",                    "Inhibits muscle protein synthesis"),
                ("Diet / low-fat versions",    "You need healthy fats and full-calorie foods"),
            ],
        },
        "Vegetarian": {
            "prioritise": [
                ("Soya Chunks",                   "52 g protein/100 g — single best veg protein source"),
                ("Paneer",                        "18 g protein + healthy fat — calorie dense"),
                ("Tofu",                          "Plant-based protein + low saturated fat"),
                ("Almonds / Peanuts / Cashews",   "Calorie-dense healthy fats + protein"),
                ("Full-fat Milk & Curd",          "Protein + fat + calcium — easy to add"),
                ("Banana",                        "Fast energy, potassium, easy pre-workout fuel"),
                ("Brown Rice / Whole Wheat Chapati","Complex carbs for sustained energy"),
                ("Rajma / Chana Dal / Moong Dal", "Protein + fiber + iron — great for muscle repair"),
                ("Dates",                         "Natural sugar + iron; excellent calorie booster"),
                ("Ghee (in moderation)",          "Healthy saturated fat — 1–2 tsp/day"),
                ("Peanut Butter (natural)",       "Calorie-dense + protein — best veg mass gainer snack"),
            ],
            "limit": [
                ("Ultra-processed junk food",  "Adds fat without muscle-building nutrients"),
                ("Excessive sugar / sweets",    "Causes fat gain, not lean muscle"),
                ("Skipping meals",             "Breaks muscle-building anabolic state — eat every 3 hrs"),
                ("Diet / low-fat versions",    "You need full-fat dairy and calorie-dense foods"),
                ("Cardio-only workouts",       "Add strength training to turn surplus into muscle"),
            ],
        },
    },
}

# ── Weekly motivational tips ────────────────────────────────────────────────────
WEEKLY_TIPS = {
    GOAL_LOSE: [
        "🌱 **Week 1** — Focus on habits, not the scale. Build your meal-prep routine and cut sugary drinks.",
        "💧 **Week 2** — Add 30 min of walking daily. Drink 2.5+ litres of water. You may notice early weight drop.",
        "🔥 **Week 3** — Add 2 days of resistance training. Muscle burns fat even at rest.",
        "📊 **Week 4** — Track progress. Celebrate non-scale victories: energy, sleep, digestion.",
        "🥗 **Week 5** — Introduce meal variety so you don't hit a plateau. Rotate protein sources.",
        "🧘 **Week 6** — Manage stress — cortisol causes belly fat retention. Try 10 min of meditation.",
        "💪 **Week 7+** — You're building a lifestyle, not just dieting. Stay consistent, not perfect.",
    ],
    GOAL_GAIN: [
        "🌱 **Week 1** — Add one extra meal or snack daily. Focus on calorie-dense whole foods.",
        "💪 **Week 2** — Start a resistance training program (squats, push-ups, rows). Muscle needs stimulus.",
        "🍌 **Week 3** — If gaining feels slow, add a banana + peanut butter snack post-workout.",
        "📊 **Week 4** — Check your weight Thursday AM. Expect 0.3–0.5 kg gain. Adjust eating if less.",
        "🥚 **Week 5** — Prioritise protein at every meal. Your muscles are rebuilding stronger.",
        "😴 **Week 6** — Sleep 7–9 hours. Growth hormone that builds muscle releases during deep sleep.",
        "💡 **Week 7+** — Weight gain is a marathon. Consistency over weeks builds real, lasting size.",
    ],
}

# ── Safety guidelines ──────────────────────────────────────────────────────────
SAFETY_GUIDELINES = {
    GOAL_LOSE: [
        ("⚖️ Minimum Calories",      "Never go below 1200 kcal/day (women) or 1500 kcal/day (men). Extreme deficits cause muscle loss, nutrient deficiencies, and metabolic slowdown."),
        ("📉 Safe Rate of Loss",     "Aim for 0.25–0.5 kg per week. Faster loss = muscle being broken down, not fat."),
        ("🥩 Protein is Essential",  "Keep protein high (0.8–1.2 g/kg body weight) to preserve muscle mass while losing fat."),
        ("🚫 No Crash Diets",        "Liquid diets, very-low-calorie plans, or extreme fasting are NOT recommended — they cause rebound weight gain."),
        ("🏃 Exercise Both Types",   "Combine cardio (walking, cycling) with strength training for optimal fat loss results."),
        ("💊 Supplements Carefully", "Fat-burning supplements are largely unproven and can have serious side effects. Consult your doctor first."),
        ("🩺 See a Doctor If...",    "You lose > 1 kg/week, feel dizzy or fatigued, have abnormal lab results, or have diabetes/heart disease."),
    ],
    GOAL_GAIN: [
        ("⚖️ Maximum Surplus",       "Stay within a 300–500 kcal/day surplus. Excess beyoond this causes fat gain, not muscle gain."),
        ("📈 Safe Rate of Gain",     "Aim for 0.25–0.5 kg/week. Faster gain mostly means fat accumulation."),
        ("💪 Strength Training",     "Without resistance training, calorie surplus becomes fat — not muscle. Train at least 3×/week."),
        ("🥩 Protein Target",         "Consume 1.5–1.8 g of protein per kg body weight, spread across all meals."),
        ("🚫 Not All Calories Equal","Avoid junk food to hit calorie goals. This builds fat and causes inflammation, not muscle."),
        ("😴 Sleep is Non-Negotiable","Growth hormone — the primary muscle-building hormone — is released during deep sleep. Aim for 7–9 hours."),
        ("🩺 See a Doctor If...",    "You gain > 1 kg/week unexpectedly, have oedema/swelling, feel fatigued, or have heart/kidney issues."),
    ],
}

# ── Disease-specific cautions ───────────────────────────────────────────────────
DISEASE_WEIGHT_CAUTIONS = {
    "Diabetes": {
        GOAL_LOSE: "✅ Weight loss is highly recommended — even 5-10% reduction dramatically improves blood sugar control. Avoid extreme calorie restriction; consult your diabetologist for medication adjustments.",
        GOAL_GAIN: "⚠️ Weight gain is generally not recommended if BMI ≥ 25. Focus on lean muscle gain only with medical supervision.",
    },
    "Hypertension": {
        GOAL_LOSE: "✅ Weight loss reduces blood pressure significantly. Reduce sodium throughout the plan. Avoid high-intensity workouts without medical clearance.",
        GOAL_GAIN: "⚠️ Weight gain increases cardiovascular risk. Only pursue if genuinely underweight and with doctor approval.",
    },
    "Anemia": {
        GOAL_LOSE: "⚠️ Ensure iron and Vitamin B12 remain adequate during calorie restriction. Monitor energy levels closely.",
        GOAL_GAIN: "✅ Gaining weight is often beneficial. Prioritise iron-rich foods: soya chunks, rajma, spinach with Vitamin C.",
    },
    "Obesity": {
        GOAL_LOSE: "✅ Strongly recommended. Even 10% weight loss reduces risk of diabetes, hypertension, and joint problems. Start slowly — even 1200 kcal is appropriate with medical supervision.",
        GOAL_GAIN: "🚫 Weight gain is contraindicated. Please work with a registered dietitian for a structured weight-loss plan.",
    },
    "PCOS": {
        GOAL_LOSE: "✅ Weight loss of even 5% can restore menstrual regularity and improve hormonal balance. Low-GI diet is key.",
        GOAL_GAIN: "⚠️ If underweight with PCOS, work closely with a gynaecologist and dietitian before starting.",
    },
    "Osteoporosis": {
        GOAL_LOSE: "⚠️ Ensure calcium (1000-1200 mg/day) and Vitamin D remain adequate. Avoid impact exercises that risk fractures.",
        GOAL_GAIN: "✅ Gaining weight (especially muscle) improves bone density. Include resistance training and calcium-rich foods.",
    },
}


# ── Public API ─────────────────────────────────────────────────────────────────

def get_weight_goal_recommendation(profile: dict) -> tuple[str, str]:
    """
    Returns (recommended_goal, reasoning) based on BMI and health conditions.
    """
    bmi      = compute_bmi(float(profile.get("weight_kg", 70)),
                            float(profile.get("height_cm", 170)))
    cat, _   = bmi_category(bmi)
    diseases = profile.get("diseases", [])

    if "Obesity" in diseases or bmi >= 30:
        return GOAL_LOSE, f"BMI {bmi} ({cat}) — weight loss is strongly recommended to reduce health risks."
    elif bmi >= 25:
        return GOAL_LOSE, f"BMI {bmi} ({cat}) — gradual weight loss will improve energy and long-term health."
    elif bmi < 18.5:
        return GOAL_GAIN, f"BMI {bmi} ({cat}) — healthy weight gain with nutrient-dense foods is recommended."
    else:
        return GOAL_MAINTAIN, f"BMI {bmi} ({cat}) — you are in the healthy range. Maintain your current weight."


def compute_weight_plan(profile: dict, goal: str, target_weight_kg: float = None) -> dict:
    """
    Compute a personalised weight management plan.
    Returns a dict with calorie targets, macros, timeline, etc.
    """
    age      = float(profile.get("age", 30))
    gender   = profile.get("gender", "Male")
    weight   = float(profile.get("weight_kg", 70))
    height   = float(profile.get("height_cm", 170))
    activity = profile.get("activity_level", "Moderately Active")

    # BMR (Mifflin-St Jeor)
    if gender == "Male":
        bmr = 10 * weight + 6.25 * height - 5 * age + 5
    else:
        bmr = 10 * weight + 6.25 * height - 5 * age - 161

    tdee = bmr * ACTIVITY_MULTIPLIERS.get(activity, 1.55)
    bmi  = compute_bmi(weight, height)

    if goal == GOAL_LOSE:
        daily_target = tdee - 500
        min_cal      = MIN_KCAL_FEMALE if gender == "Female" else MIN_KCAL_MALE
        daily_target = max(daily_target, min_cal)
        weekly_change = -SAFE_WEEKLY_LOSS_KG
        protein_g = round(weight * 1.2, 1)   # preserve muscle
        carbs_pct, fat_pct = 0.40, 0.28
    elif goal == GOAL_GAIN:
        daily_target = tdee + 350
        weekly_change = SAFE_WEEKLY_GAIN_KG
        protein_g = round(weight * 1.6, 1)   # build muscle
        carbs_pct, fat_pct = 0.50, 0.25
    else:
        daily_target = tdee
        weekly_change = 0
        protein_g = round(weight * ACTIVITY_PROTEIN_PER_KG.get(activity, 1.2), 1)
        carbs_pct, fat_pct = 0.45, 0.30

    remaining_kcal = daily_target - protein_g * 4
    fat_g   = round(daily_target * fat_pct / 9, 1)
    carbs_g = round(daily_target * carbs_pct / 4, 1)

    weeks_to_goal = None
    if target_weight_kg and weekly_change != 0:
        diff = target_weight_kg - weight
        if (goal == GOAL_LOSE and diff < 0) or (goal == GOAL_GAIN and diff > 0):
            weeks_to_goal = round(abs(diff) / abs(weekly_change))

    return {
        "tdee":              round(tdee),
        "daily_target":      round(daily_target),
        "weekly_change_kg":  weekly_change,
        "bmi":               bmi,
        "protein_g":         protein_g,
        "carbs_g":           carbs_g,
        "fat_g":             fat_g,
        "weeks_to_goal":     weeks_to_goal,
        "calorie_deficit_surplus": round(daily_target - tdee),
    }


def get_weekly_meal_plan(goal: str) -> dict:
    """Return the 7-day meal plan dict for the given goal."""
    if goal == GOAL_LOSE:
        return MEAL_PLAN_LOSS
    elif goal == GOAL_GAIN:
        return MEAL_PLAN_GAIN
    return MEAL_PLAN_LOSS


def filter_meal_items(items: list, diet_pref: str) -> list:
    """
    Filter / substitute meal items based on diet preference.
    Items are tuples of (food_name, qty, kcal, note).
    Returns a new list with non-veg items replaced by appropriate substitutes.
    """
    if diet_pref == "Non-Vegetarian":
        return items

    result = []
    for item in items:
        name = item[0]
        if diet_pref == "Vegetarian":
            if name in _MEAT_FISH:          # covers both eggs and meat/fish
                sub = _SUB_VEG.get(name)
                if sub:
                    result.append(sub)
                # If no substitute defined, skip the item (shouldn't happen)
            else:
                result.append(item)
        elif diet_pref == "Eggetarian":
            if name in _MEAT_ONLY:          # only replace meat/fish, keep eggs
                sub = _SUB_EGG.get(name)
                if sub:
                    result.append(sub)
                else:
                    sub = _SUB_VEG.get(name)
                    if sub:
                        result.append(sub)
            else:
                result.append(item)  # eggs pass through
    return result


def get_goal_foods(goal: str, diet_pref: str = "Non-Vegetarian") -> dict:
    """Return prioritise/limit food lists for the goal and diet preference."""
    goal_dict = GOAL_FOODS.get(goal, GOAL_FOODS[GOAL_LOSE])
    # Fall back to Non-Vegetarian if the specific pref key doesn't exist
    return goal_dict.get(diet_pref, goal_dict.get("Non-Vegetarian", {}))


def get_safety_guidelines(goal: str, profile: dict) -> tuple[list, dict]:
    """
    Returns (guidelines_list, disease_cautions_dict).
    guidelines_list: list of (title, description) tuples
    disease_cautions_dict: {disease: caution_string}
    """
    guidelines = SAFETY_GUIDELINES.get(goal, [])
    diseases   = profile.get("diseases", [])
    cautions   = {}
    for d in diseases:
        if d in DISEASE_WEIGHT_CAUTIONS and goal in DISEASE_WEIGHT_CAUTIONS[d]:
            cautions[d] = DISEASE_WEIGHT_CAUTIONS[d][goal]
    return guidelines, cautions


def get_weekly_tips(goal: str) -> list[str]:
    """Return motivational weekly tips list for the goal."""
    return WEEKLY_TIPS.get(goal, [])

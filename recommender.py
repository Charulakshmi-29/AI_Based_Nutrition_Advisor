"""
recommender.py  (v2 — Profile-Aware)
Prediction + Recommendation Engine
  • compute_personalized_targets()  — BMR / TDEE based daily targets
  • predict_nutrition_status()      — now uses bmi + activity_level_enc
  • get_recommendations()           — adds age/gender/activity context tips
  • get_disease_tips()              — returns disease-specific dietary guidance
"""

import os
import numpy as np
import joblib

MODEL_PATH = os.path.join("models", "nutrition_model.pkl")
LE_PATH    = os.path.join("models", "label_encoder.pkl")

# Must match train_model.py FEATURES list exactly
FEATURES = [
    "avg_protein",
    "avg_iron",
    "avg_vitamin_c",
    "avg_fiber",
    "avg_calories",
    "bmi",
    "activity_level_enc",
]

# ── Activity level tables ──────────────────────────────────────────────────────
ACTIVITY_LEVELS = [
    "Sedentary",
    "Lightly Active",
    "Moderately Active",
    "Very Active",
    "Extremely Active",
]
ACTIVITY_ENC  = {lv: i for i, lv in enumerate(ACTIVITY_LEVELS)}

# Harris-Benedict activity multipliers for TDEE
ACTIVITY_MULTIPLIERS = {
    "Sedentary":         1.200,   # desk job, little/no exercise
    "Lightly Active":    1.375,   # light exercise 1–3 days/week
    "Moderately Active": 1.550,   # moderate exercise 3–5 days/week
    "Very Active":       1.725,   # hard exercise 6–7 days/week
    "Extremely Active":  1.900,   # very hard exercise / physical job
}

# Protein targets (g per kg body weight) by activity
ACTIVITY_PROTEIN_PER_KG = {
    "Sedentary":         0.8,
    "Lightly Active":    1.0,
    "Moderately Active": 1.2,
    "Very Active":       1.5,
    "Extremely Active":  1.8,
}

# ── Disease-specific dietary tips ──────────────────────────────────────────────
DISEASE_TIPS: dict[str, list[str]] = {
    "Diabetes": [
        "Choose low-glycemic index (GI) foods: oats, legumes, leafy greens.",
        "Avoid refined carbohydrates (maida, white rice in large portions).",
        "Distribute meals evenly — 3 main meals + 2 small snacks — to manage blood sugar.",
        "Cinnamon and bitter gourd (karela) may help regulate blood glucose levels.",
        "Opt for whole grains like brown rice, millet (bajra, ragi) over polished grains.",
    ],
    "Hypertension": [
        "Limit sodium — avoid pickles, papads, packaged snacks, and excess table salt.",
        "Increase potassium-rich foods: bananas, potatoes, spinach, dal.",
        "Follow a DASH-style diet: more fruits, vegetables, lower-fat options.",
        "Avoid alcohol and reduce caffeine to two cups per day.",
        "Garlic consumed daily may have a mild blood-pressure-lowering effect.",
    ],
    "Anemia": [
        "Prioritise iron-rich foods at every meal: soya chunks, spinach, rajma.",
        "Always combine iron sources with Vitamin C (lemon juice, guava) to triple absorption.",
        "Avoid tea/coffee for at least 1 hour after eating iron-rich meals.",
        "Cook in cast-iron cookware — it naturally increases the iron content of food.",
        "Ask your doctor about iron supplements if dietary iron remains insufficient.",
    ],
    "Obesity": [
        "Aim for a moderate calorie deficit (300–500 kcal/day below your TDEE).",
        "Prioritise high-protein, high-fiber foods to stay full for longer.",
        "Swap fried snacks for roasted makhana, cucumber sticks, or a small handful of nuts.",
        "Eat slowly and mindfully; use smaller plates to naturally reduce portions.",
        "Incorporate at least 30 minutes of moderate physical activity daily.",
    ],
    "PCOS": [
        "Follow a low-glycemic diet; reduce refined carbs and sugary beverages.",
        "Increase inositol-rich foods: whole grains, legumes, and citrus fruits.",
        "Include anti-inflammatory foods: turmeric, ginger, berries, and fatty fish.",
        "Eat 25–30 g of fiber per day to regulate insulin and hormone levels.",
        "Limit dairy and processed foods; consider plant-based protein sources.",
    ],
    "Osteoporosis": [
        "Ensure 1000–1200 mg calcium daily: milk, curd, ragi, sesame seeds.",
        "Get adequate Vitamin D — spend 15–20 minutes in morning sunlight daily.",
        "Limit excessive salt and caffeine, which can increase calcium excretion.",
        "Include weight-bearing and resistance exercises to maintain bone strength.",
        "Avoid very high-fiber supplements alongside calcium-rich meals.",
    ],
    "Thyroid Issues": [
        "Avoid excessive raw cruciferous vegetables (cabbage, broccoli) if hypothyroid.",
        "Ensure adequate iodine from iodised salt, seafood, and dairy.",
        "Selenium-rich foods (sunflower seeds, tuna) support healthy thyroid function.",
        "Limit soy consumption — it may interfere with thyroid hormone absorption.",
        "Take thyroid medication on an empty stomach; wait 30–60 min before eating.",
    ],
    "Lactose Intolerant": [
        "Use lactose-free milk, almond milk, or soy milk as dairy alternatives.",
        "Curd/yogurt is often tolerated better than milk due to live bacteria.",
        "Source calcium from non-dairy foods: ragi, sesame seeds, almonds, leafy greens.",
        "Small amounts of paneer may be better tolerated than liquid milk.",
        "Read food labels carefully — lactose can hide in packaged sauces and breads.",
    ],
    "Celiac Disease": [
        "Strictly avoid all gluten sources: wheat, barley, rye (maida, suji/rava, daliya).",
        "Safe grains include rice, corn, millet (bajra, jowar, ragi), and amaranth.",
        "Always check labels on packaged foods — gluten hides in sauces and seasonings.",
        "Ensure adequate fiber from gluten-free whole grains and vegetables.",
        "Watch for iron, calcium, and B-vitamin deficiencies common in celiac disease.",
    ],
}

# ── Core deficiency recommendations ───────────────────────────────────────────
RECOMMENDATIONS = {
    "balanced": {
        "message": "🎉 Great job! Your diet is well-balanced across all key nutrients.",
        "tips": [
            "Keep maintaining your current diverse diet.",
            "Stay hydrated — aim for 8–10 glasses of water daily.",
            "Incorporate a variety of colourful vegetables each week.",
            "Consider seasonal fruits to keep micronutrients optimal.",
            "Regular physical activity enhances nutrient absorption.",
        ],
        "foods": [],
    },
    "protein_deficient": {
        "message": "⚠️ Your protein intake is below your personalised daily requirement.",
        "tips": [
            "Aim to hit your body-weight-based protein target spread across all meals.",
            "Combine plant proteins (dal + rice) for a complete amino-acid profile.",
            "Curd/Greek yogurt is an easy high-protein snack anytime.",
            "Add a handful of peanuts or almonds as a mid-morning or evening snack.",
            "Soaking and sprouting legumes increases their protein bioavailability.",
        ],
        "foods": [
            {"name": "Eggs (Boiled)",    "reason": "~13 g protein per 100 g — easy to cook & versatile."},
            {"name": "Dal (Lentils)",    "reason": "~9 g protein per 100 g — high in fiber & iron too."},
            {"name": "Paneer",           "reason": "~18 g protein per 100 g — excellent calcium source."},
            {"name": "Chicken (Cooked)", "reason": "~27 g protein per 100 g — lean & nutrient-dense."},
            {"name": "Soya Chunks",      "reason": "~52 g protein per 100 g — top plant-based source."},
        ],
    },
    "iron_deficient": {
        "message": "⚠️ Your iron intake is below your personalised daily requirement.",
        "tips": [
            "Eat Vitamin-C-rich foods alongside iron sources to boost absorption.",
            "Avoid tea/coffee immediately after meals — tannins block iron absorption.",
            "Cook in cast-iron cookware to naturally increase the iron in your food.",
            "Soak and sprout legumes before cooking to increase iron bioavailability.",
            "A small piece of jaggery (gud) after meals is a traditional iron booster.",
        ],
        "foods": [
            {"name": "Spinach (Palak)",      "reason": "~2.7 mg iron per 100 g — also rich in vitamins."},
            {"name": "Soya Chunks",           "reason": "~10.4 mg iron per 100 g — highest plant-based source."},
            {"name": "Dates",                 "reason": "~0.9 mg iron + natural energy boost."},
            {"name": "Peanuts",               "reason": "~4.6 mg iron per 100 g — affordable & filling."},
            {"name": "Rajma (Kidney Beans)",  "reason": "~2.9 mg iron per 100 g — protein + fiber bonus."},
        ],
    },
    "vitamin_deficient": {
        "message": "⚠️ Your Vitamin C intake is below your personalised daily requirement.",
        "tips": [
            "Eat raw fruits and vegetables — heat destroys much of the Vitamin C.",
            "Start your day with fresh amla juice or a glass of nimbu pani.",
            "Add tomatoes or bell peppers to every meal for a Vitamin C boost.",
            "Store fruits and vegetables correctly to preserve their Vitamin C content.",
            "Squeezing lemon over iron-rich foods also helps iron absorption.",
        ],
        "foods": [
            {"name": "Amla (Gooseberry)", "reason": "~445 mg Vitamin C per 100 g — extremely potent."},
            {"name": "Guava",             "reason": "~228 mg Vitamin C per 100 g — great as a snack."},
            {"name": "Orange",            "reason": "~53 mg Vitamin C per 100 g — refreshing & accessible."},
            {"name": "Broccoli",          "reason": "~89 mg Vitamin C per 100 g — also high in fiber."},
            {"name": "Aloo Gobi",         "reason": "~35 mg Vitamin C per 100 g — common Indian dish."},
        ],
    },
    "fiber_deficient": {
        "message": "⚠️ Your dietary fiber intake is below your personalised daily requirement.",
        "tips": [
            "Switch from white rice to brown rice, or double up on vegetables (sabzi).",
            "Include at least one whole-grain food (oats, ragi, jowar) at each meal.",
            "Eat fruits with their skin (apple, guava) for extra insoluble fiber.",
            "Add a tablespoon of flaxseeds or chia seeds to your morning smoothie.",
            "Replace maida (refined flour) with atta (whole wheat) in rotis and parathas.",
        ],
        "foods": [
            {"name": "Oats",                 "reason": "~10.6 g fiber per 100 g — excellent breakfast option."},
            {"name": "Rajma (Kidney Beans)", "reason": "~6.4 g fiber per 100 g — hearty & filling."},
            {"name": "Guava",                "reason": "~5.4 g fiber per 100 g — easy fruity snack."},
            {"name": "Whole Wheat Chapati",  "reason": "~12.2 g fiber per 100 g — staple high-fiber food."},
            {"name": "Almonds",              "reason": "~12.5 g fiber per 100 g — healthy snack choice."},
        ],
    },
}


# ── Public API ─────────────────────────────────────────────────────────────────

def compute_personalized_targets(profile: dict) -> dict:
    """
    Compute personalized daily nutrient targets using the Mifflin-St Jeor BMR
    equation and an activity multiplier (TDEE).

    Parameters
    ----------
    profile : dict
        Keys: age, gender, weight_kg, height_cm, activity_level

    Returns
    -------
    dict with keys matching RECOMMENDED_DAILY_VALUES in nutrition_db.py
    """
    age      = float(profile.get("age",            30))
    gender   = profile.get("gender",               "Male")
    weight   = float(profile.get("weight_kg",      70))
    height   = float(profile.get("height_cm",      170))
    activity = profile.get("activity_level",       "Moderately Active")

    # Mifflin-St Jeor BMR
    if gender == "Male":
        bmr          = 10 * weight + 6.25 * height - 5 * age + 5
        iron_target  = 8
        vitc_target  = 90
        fiber_target = 38
    else:
        bmr          = 10 * weight + 6.25 * height - 5 * age - 161
        iron_target  = 18 if age < 51 else 8   # post-menopausal women need less
        vitc_target  = 75
        fiber_target = 25

    # Add extra iron for anaemia
    diseases = profile.get("diseases", [])
    if "Anemia" in diseases:
        iron_target = max(iron_target + 5, 25)

    tdee           = bmr * ACTIVITY_MULTIPLIERS.get(activity, 1.55)
    protein_target = weight * ACTIVITY_PROTEIN_PER_KG.get(activity, 1.2)

    # Obesity bump: slight calorie reduction target
    if "Obesity" in diseases:
        tdee = max(tdee - 400, 1200)

    return {
        "calories":    round(tdee),
        "protein_g":   round(protein_target, 1),
        "iron_mg":     iron_target,
        "vitamin_c_mg":vitc_target,
        "fiber_g":     fiber_target,
        "carbs_g":     round(tdee * 0.50 / 4, 1),  # 50 % of cals from carbs
        "fat_g":       round(tdee * 0.30 / 9, 1),  # 30 % of cals from fat
    }


def compute_bmi(weight_kg: float, height_cm: float) -> float:
    """Return BMI rounded to 1 decimal place."""
    h = height_cm / 100.0
    return round(weight_kg / (h * h), 1)


def bmi_category(bmi: float) -> tuple[str, str]:
    """
    Return (category string, emoji) for the given BMI.
    """
    if bmi < 18.5:
        return "Underweight", "⚠️"
    elif bmi < 25.0:
        return "Normal Weight", "✅"
    elif bmi < 30.0:
        return "Overweight", "⚠️"
    else:
        return "Obese", "🔴"


def predict_nutrition_status(weekly_avg_dict: dict, profile: dict = None) -> str:
    """
    Predict nutritional deficiency status.

    Parameters
    ----------
    weekly_avg_dict : dict
        Keys: avg_protein, avg_iron, avg_vitamin_c, avg_fiber, avg_calories
    profile : dict  (optional)
        Keys: age, gender, weight_kg, height_cm, activity_level, diseases

    Returns
    -------
    str — one of: balanced / protein_deficient / iron_deficient /
                  vitamin_deficient / fiber_deficient
    """
    if not os.path.exists(MODEL_PATH) or not os.path.exists(LE_PATH):
        raise FileNotFoundError(
            "Model files not found. Please run `python train_model.py` first."
        )

    clf = joblib.load(MODEL_PATH)
    le  = joblib.load(LE_PATH)

    # Derive profile features
    bmi_val      = 22.0  # healthy default
    activity_enc = 2     # Moderately Active default

    if profile:
        w = float(profile.get("weight_kg", 70))
        h = float(profile.get("height_cm", 170))
        bmi_val      = compute_bmi(w, h)
        activity_enc = ACTIVITY_ENC.get(
            profile.get("activity_level", "Moderately Active"), 2
        )

    feature_row = np.array([[
        weekly_avg_dict.get("avg_protein",   0),
        weekly_avg_dict.get("avg_iron",      0),
        weekly_avg_dict.get("avg_vitamin_c", 0),
        weekly_avg_dict.get("avg_fiber",     0),
        weekly_avg_dict.get("avg_calories",  0),
        bmi_val,
        activity_enc,
    ]])

    y_pred_enc = clf.predict(feature_row)
    return le.inverse_transform(y_pred_enc)[0]


def get_disease_tips(diseases: list) -> dict:
    """
    Return {disease_name: [tip, ...]} for all diseases in the list.
    Skips "None" entries.
    """
    return {
        d: DISEASE_TIPS[d]
        for d in diseases
        if d and d != "None" and d in DISEASE_TIPS
    }


def get_recommendations(deficiency_label: str, profile: dict = None) -> dict:
    """
    Return personalised recommendations, augmented with age/gender/activity
    context tips derived from the user profile.

    Returns
    -------
    dict with keys: message (str), tips (list[str]), foods (list[dict])
    """
    base = {k: list(v) if isinstance(v, list) else v
            for k, v in RECOMMENDATIONS.get(
                deficiency_label, RECOMMENDATIONS["balanced"]
            ).items()}

    if not profile:
        return base

    extra_tips = []
    activity = profile.get("activity_level", "")
    age      = int(profile.get("age",    30))
    gender   = profile.get("gender",     "Male")

    # Activity-based tip
    if activity in ("Very Active", "Extremely Active"):
        extra_tips.append(
            "As a highly active person your protein and calorie needs are elevated — "
            "ensure post-workout meals include fast-absorbing protein (curd, eggs, whey)."
        )
    elif activity == "Sedentary":
        extra_tips.append(
            "With a sedentary lifestyle, avoid excess calorie-dense foods. "
            "Even 20 minutes of walking daily improves nutrient metabolism."
        )

    # Age-based tip
    if age >= 50:
        extra_tips.append(
            "After age 50, bone density declines faster — prioritise calcium "
            "(ragi, sesame seeds, dairy) and Vitamin D (morning sunlight)."
        )
    if age < 25:
        extra_tips.append(
            "During your growth years, iron and calcium are especially important. "
            "Include dairy, leafy greens, and legumes daily."
        )

    # Gender-based tip
    if gender == "Female" and age < 51:
        extra_tips.append(
            "Women of reproductive age need ~18 mg iron/day to compensate for menstrual losses — "
            "include spinach, soya chunks or rajma regularly."
        )

    base["tips"] = base.get("tips", []) + extra_tips
    return base


# ── Quick smoke test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_profile = {
        "age":            28,
        "gender":         "Female",
        "weight_kg":      58,
        "height_cm":      163,
        "activity_level": "Moderately Active",
        "diseases":       ["Anemia"],
    }
    test_input = {
        "avg_protein":   35,
        "avg_iron":       6,
        "avg_vitamin_c": 80,
        "avg_fiber":     22,
        "avg_calories": 1800,
    }
    try:
        label   = predict_nutrition_status(test_input, test_profile)
        rec     = get_recommendations(label, test_profile)
        targets = compute_personalized_targets(test_profile)
        dtips   = get_disease_tips(test_profile["diseases"])

        print(f"Predicted label : {label}")
        print(f"Targets         : {targets}")
        print(f"BMI             : {compute_bmi(58.0, 163.0)}")
        print(f"\nMessage : {rec['message']}")
        print("\nTips:")
        for t in rec["tips"]:
            print(f"  • {t}")
        print("\nDisease tips:")
        for disease, tips in dtips.items():
            print(f"\n  [{disease}]")
            for t in tips:
                print(f"    – {t}")
    except FileNotFoundError as e:
        print(e)

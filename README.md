# AI-Based Personalized Nutrition Advisor

A Streamlit web app that tracks what you eat, compares it with targets personalised to your body and activity level, and uses a machine-learning model to flag likely nutrient deficiencies with food suggestions to fix them.

## Features

- **Profile-aware targets:** daily calorie and nutrient targets calculated from age, gender, height, weight and activity level (BMR/TDEE), plus BMI and BMI category.
- **Meal logging:** log meals from a built-in food database; logs are saved per user.
- **Deficiency prediction:** a Random Forest classifier reads your 7-day nutrient averages, BMI and activity level and predicts one of five states: balanced, protein-deficient, iron-deficient, vitamin-deficient or fiber-deficient.
- **Recommendations:** foods and tips for the predicted deficiency, plus diet guidance for selected health conditions.
- **Weight plan:** lose / gain / maintain plans with a weekly meal plan, goal foods and safety guidelines, filtered for Vegetarian, Eggetarian or Non-Vegetarian diets.
- **Interactive charts** built with Plotly.

## App pages

| Page | What it does |
| --- | --- |
| Log My Meals | Set up your profile and log daily meals |
| My Nutrition Report | Personalised targets, ML prediction and recommendations |
| Weight Plan | Goal-based weight plan and weekly meal plan |
| About | Project overview |

## Tech stack

Python · Streamlit · scikit-learn (Random Forest) · pandas · NumPy · Plotly · joblib

## Project structure

```
app.py             Streamlit app (all pages)
nutrition_db.py    Built-in food database and lookups
recommender.py     Targets (BMR/TDEE), BMI, prediction and recommendations
weight_advisor.py  Weight goals, meal plans, diet-preference filtering
train_model.py     Generates the training data and trains the model
requirements.txt
```

Generated at runtime (not committed): `models/` (trained model) and `data/` (user logs and profiles).

## How to run

```bash
python -m venv venv
# Windows: venv\Scripts\activate    macOS/Linux: source venv/bin/activate
pip install -r requirements.txt

python train_model.py      # trains the model and saves it to models/
streamlit run app.py       # opens the app at http://localhost:8501
```

## Notes

- The model is trained on a **synthetic dataset** (600 samples) generated in `train_model.py` from realistic nutrient ranges, so predictions are for demonstration and learning, not medical advice.
- Feature importances from training show protein, iron, fiber and vitamin C averages drive most predictions; BMI and activity level personalise them.

## Disclaimer

This project is for educational purposes only and does not replace advice from a doctor or registered dietitian.

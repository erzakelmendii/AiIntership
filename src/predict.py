import sys
import joblib
from utils import clean_text

model = joblib.load("models/tfidf_svc.joblib")


if len(sys.argv) < 2:
    print('Usage: python src/predict.py "Your sentence here"')
    sys.exit(1)

text = clean_text(" ".join(sys.argv[1:]))
pred = model.predict([text])[0]

print(f"Prediction: {pred}")

if hasattr(model, "predict_proba"):
    proba = model.predict_proba([text])[0].max()
    print(f"Confidence: {proba:.3f}")

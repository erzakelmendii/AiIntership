# The goal it was to build a small but complete ML project that takes a news headline/text and predicts one of 4 categories:

Business · Sci/Tech · Sports · World


## 📂 Project Structure  

AI-Linkplus/  
├─ data/  
│  ├─ dataset.csv          # Cleaned dataset used for training/testing  
│  └─ train.csv            # Raw dataset (ignored in git)  
├─ models/  
│  └─ tfidf_svc.joblib     # Final saved model 
├─ src/  
│  ├─ prepare_dataset.py   # Preprocess & clean dataset  
│  ├─ train.py             # Train and save model  
│  ├─ evaluate.py          # Evaluate trained model + confusion matrix  
│  ├─ compare_models.py    # Compare Logistic Regression, SVC, Naive Bayes  
│  ├─ predict.py           # Predict category for new text input  
│  └─ utils.py             # Helper functions  
├─ confusion_matrix.png    # Visualization of model performance  
├─ requirements.txt        # Dependencies  
├─ README.md               # Project documentation  
└─ .gitignore              # Ignore virtual environment, caches, large files  


1. How to run (quick start)

Install deps

py -m pip install -r requirements.txt


2. Prepare data (reads the public CSV, cleans text, writes data/dataset.csv)

py src/prepare_dataset.py


3. Train model (TF-IDF + Linear SVC by default)

py src/train.py


4. Evaluate + confusion matrix

py src/evaluate.py


This prints Accuracy/Precision/Recall/F1 and saves confusion_matrix.png.

5. Try a prediction

py src/predict.py "NASA launches new telescope into orbit"
# → Sci/Tech




# Results (final model)

1. Model: TF-IDF + Linear SVC

2. Accuracy: ~92.6%

3. Macro Precision/Recall/F1: ~0.926

 # Example: 
"NASA launches new telescope into orbit"        → Sci/Tech
"The stock market falls after oil prices rise"  → Business
"Barcelona wins the Champions League final"     → Sports
"Government announces new international policy" → Business (World overlap)

# Error analysis (short & honest)

Business vs World: Business can also appear as business/world with headlines about international trade/policy; TF-IDF picks up on common Business words, such as trade, market, policy.


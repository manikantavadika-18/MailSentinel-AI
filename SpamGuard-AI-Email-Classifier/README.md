# SpamGuard AI — Email/SMS Spam Classifier

A Flask web application that classifies a text message as **Spam** or **Ham** using TF-IDF features and Multinomial Naive Bayes.

## Project contents

- `app.py` — Flask web app and prediction API
- `train_model.py` — reproducible model training script
- `spam_model.pkl` — trained Naive Bayes model
- `tfidf_vectorizer.pkl` — fitted TF-IDF vectorizer
- `templates/index.html` — responsive user interface
- `data/SMSSpamCollection` — UCI SMS Spam Collection dataset
- `data/dataset_README.txt` — dataset information

## Model evaluation

- Unique messages used: 5169
- Training messages: 4135
- Test messages: 1034
- Accuracy on the held-out test split: **97.58%**

## Run locally

Use Python with the versions in `requirements.txt`.

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
# source venv/bin/activate

python -m pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000

## Retrain the model

The dataset is already included in `data/`.

```bash
python train_model.py
```

This recreates `spam_model.pkl` and `tfidf_vectorizer.pkl` in the project root.

## API

- `GET /api/health` — checks whether model files are present
- `POST /predict` — JSON body: `{"message": "your text here"}`

The prediction is a machine-learning estimate, not a guarantee that a message is safe.

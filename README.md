<div align="center">

# Suicide-Risk Text Classifier

**A bidirectional LSTM that flags signs of suicidal ideation in text, with an interactive Streamlit app for single messages and whole CSV files.**

![Python](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16%2B-FF6F00?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)

</div>

> **If you are in crisis, please reach out now.** US: call or text **988**. India: AASRA **+91 22 2754 6669** (24x7). Elsewhere: [findahelpline.com](https://findahelpline.com).
>
> This is a research and learning project. It is not a clinical tool and must not be used to diagnose anyone.

---

## Why

People often show signs of distress in what they write long before they ask for help. Models like this one could help support platforms and moderators notice messages that need a human to look at them quickly. The goal is to **route attention**, never to replace a person's judgment.

## What's in the app

| Tab | What it does |
| --- | --- |
| **Analyze text** | Paste any message and get a risk probability, a prediction, and how many of its words the model recognises. Flagged results show crisis resources. |
| **Batch (CSV)** | Upload a CSV, choose the text column, and score up to 5,000 rows. See how many were flagged, a probability histogram, and a sortable table, then download the results. |
| **Model & limitations** | The architecture, the full Keras summary, and an honest list of where the model can fail. |

A **decision-threshold slider** lets you trade false alarms for missed cases. In a safety setting, missed cases are the costlier error, so a lower threshold is often the safer choice.

## Model

```mermaid
flowchart LR
    T[Text] --> TOK[Tokenizer<br/>10,000-word vocabulary] --> PAD[Pad / truncate<br/>to 200 tokens]
    PAD --> EMB[Embedding<br/>128-d] --> L1[BiLSTM<br/>64 units] --> D[Dropout 0.3] --> L2[BiLSTM<br/>32 units] --> OUT[Dense + sigmoid<br/>risk probability]
```

| Layer | Details |
| --- | --- |
| Embedding | 10,000-word vocabulary → 128-dimensional vectors |
| Bidirectional LSTM | 64 units per direction, returns sequences |
| Dropout | 30% |
| Bidirectional LSTM | 32 units per direction |
| Dense | 1 unit, sigmoid |

- **Task:** binary classification (suicidal ideation vs. not)
- **Training data:** public Reddit-based datasets from Kaggle, with posts labelled as suicidal or non-suicidal
- **Reported performance:** about 90% accuracy on the held-out test set during training

## Quick start

```bash
git clone https://github.com/Athilaaa/Suicide-detection-.git
cd Suicide-detection-
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The app opens at http://localhost:8501. To try batch scoring, upload `sample_texts.csv`.

**Use it from Python:**

```python
import predictor

model, tokenizer = predictor.load_artifacts()
probs = predictor.predict_proba(model, tokenizer, ["I feel hopeless and don't see the point anymore."])
print(predictor.label(probs[0]), f"{probs[0]:.1%}")
```

**Optional Flask API:** `python suicide-detection/app.py`, then `POST /predict` with a form field `text`.

## Project structure

```
├── streamlit_app.py            Streamlit app (main entry point)
├── predictor.py                Loading and prediction code shared by both apps
├── requirements.txt
├── sample_texts.csv            Example file for batch scoring
├── .streamlit/config.toml      App theme
└── suicide-detection/
    ├── suicide_detection_model.h5   Trained BiLSTM (Keras 3)
    ├── tokenizer.pkl                Fitted tokenizer
    ├── app.py                       Optional Flask API
    └── templates/index.html         Page for the Flask app
```

## Limitations

- **Domain shift.** Trained on social-media posts, so it may do worse on other writing styles, other languages or very short messages.
- **Fixed vocabulary.** Words outside the 10,000 most common are ignored. The app shows how much of each text was recognised so you can judge reliability.
- **It reads words, not people.** Sarcasm, quotes, lyrics or discussion *about* suicide can be flagged, and quiet or indirect distress can be missed.
- **Evaluation is limited.** Only overall accuracy was recorded. For a safety task, recall on the at-risk class matters most.

## Next steps

- Add the training notebook, so the results can be reproduced
- Report precision, recall and a confusion matrix, and tune the threshold for high recall
- Compare against a fine-tuned transformer such as DistilBERT
- Add error analysis on false negatives

## Author

**Athila Koli** · MS Data Science, Boston University
[Portfolio](https://athilaaa.github.io/Athila/) · [LinkedIn](https://www.linkedin.com/in/athilakoli) · [GitHub](https://github.com/Athilaaa)

# NeuroAlert

Early stroke risk screening from basic health records, built with scikit-learn
and Streamlit. Developed as a CBSE Class 12 AI (843) project by Vaibhavi Chhabra,
Amity International School, Pushp Vihar, Delhi NCR.

**This is a screening aid, not a diagnosis.** It supports medical judgement.

https://neuroalertai.streamlit.app/

## Setup

```bash
pip install -r requirements.txt
```

## Data

Download the public stroke dataset (5,109 de-identified records, target column
`stroke`) and place it at `data/healthcare-dataset-stroke-data.csv`.
Source used in the logbook: https://data.mendeley.com/datasets/xggs239bnw/1

## Train the model

```bash
python train_model.py --data data/healthcare-dataset-stroke-data.csv
```

This compares Logistic Regression and Random Forest, prints the metrics, and saves
the best model (by recall, then ROC-AUC) to `models/`.

## Run the app

```bash
streamlit run app.py
```

## Files

- `train_model.py`: data preparation, training, evaluation
- `app.py`: Streamlit user interface
- `models/`: saved model and metrics (created by training)
- `requirements.txt`: Python libraries

# Network Traffic Classification using ML

A machine learning project that classifies network traffic as benign or attack (DDoS) using a Random Forest model trained on the CIC-IDS2017 dataset.

## What it does

1. Loads the CIC-IDS2017 "Friday Afternoon DDoS" flow data
2. Cleans it (drops infinite and missing values, tidies column names)
3. Labels each flow as `0` (BENIGN) or `1` (attack)
4. Splits 70/30 into train and test sets (stratified) and scales the features
5. Trains a Random Forest (100 trees)
6. Prints accuracy, a classification report and the confusion matrix
7. Plots the confusion matrix and the top 10 most important features
8. Saves the trained model to `models/random_forest_model.pkl`

## Results

The Random Forest reached about **99.98% accuracy** on the test set.

## Tech

Python, pandas, NumPy, scikit-learn, Matplotlib, seaborn, joblib

## Dataset

The dataset isn't included in this repo because it's too large (about 77 MB).

1. Get it from the [Canadian Institute for Cybersecurity's CIC-IDS2017 page](https://www.unb.ca/cic/datasets/ids-2017.html).
2. Take the file `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` from the CSV files.
3. Put it in a `dataset/` folder next to `main.py`.

## Running it

```bash
pip install -r requirements.txt
python main.py
```

The trained model is written to `models/` (not committed, since it's regenerated each run).

## License

MIT, see [LICENSE](LICENSE).

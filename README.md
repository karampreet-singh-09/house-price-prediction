# House Price Prediction Project

This is a beginner-friendly Machine Learning project using Python to predict house prices based on the Kaggle House Prices dataset. 

It uses a Linear Regression model with three features:
- `GrLivArea` (Square footage)
- `BedroomAbvGr` (Number of bedrooms)
- `FullBath` (Number of bathrooms)

## Project Structure
- `dataset/` - Directory to store the dataset (`train.csv`). A sample dataset is provided.
- `model/` - Directory where the trained model is saved.
- `app.py` - Streamlit application for the web UI.
- `train.py` - Script to train the model, evaluate it, and generate plots.
- `requirements.txt` - List of Python dependencies.

## Setup Instructions

1. **Install dependencies:**
   Open your terminal/command prompt and run:
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the model:**
   Run the training script to build the model and generate evaluation plots.
   ```bash
   python train.py
   ```
   *Note: This will read `dataset/train.csv`, evaluate the model, save plots to the `output/` folder, and save the model to `model/linear_regression_model.pkl`.*

3. **Run the Web App:**
   Start the Streamlit UI to interact with your model:
   ```bash
   streamlit run app.py
   ```

## Replacing the Dataset
A small sample `train.csv` is included so the code runs out-of-the-box. To use the real Kaggle dataset:
1. Download `train.csv` from the [Kaggle House Prices dataset](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data).
2. Replace the file at `dataset/train.csv` with the downloaded file.
3. Re-run `python train.py` to train on the full dataset.

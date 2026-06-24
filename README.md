# California House Price Prediction Engine

An end-to-end Machine Learning regression pipeline built to predict median house values in California using geographic and demographic features.

## Project Performance
* Baseline Model (Linear Regression): R-squared Score = 57.58%
* Optimized Model (HistGradientBoostingRegressor): R-squared Score = 83.47%

## Repository Structure
* dataset.py: Fetches the raw data from Scikit-Learn and exports it to a structured CSV file.
* train.py: Handles feature scaling, data splitting, model training, and evaluation.
* requirements.txt: List of required dependencies.

## How to Run Locally

1. Clone the repository:
   ```bash
   git clone <your-github-repo-url>
   cd house_price
2. Install the required dependencies
   pip install -r requirements.txt
3. Generate dataset.py:
  python dataset.py
4. Train and evaluate the model:
  python train.py"# california-housing-ml" 

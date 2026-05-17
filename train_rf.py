import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from skopt import BayesSearchCV
import joblib

# 1. Load master data
df = pd.read_csv('Master_Train_Matrix.csv')

# 2. Define ALL predictors 
features = [
    'ALLSKY_SFC_SW_DWN', 'RH2M', 'PRECTOTCORR', 'T2M_MAX', 'T2M_MIN', 
    'Clay_%', 'Sand_%', 'Silt_%', 'SOC_%'
]

X = df[features]
y = df['AM_soil_moisture']

# 3. Define the hyperparameter search space for Bayesian Optimization
search_space = {
   'n_estimators': (200, 800),
   'max_depth': (5, 40),
   'min_samples_leaf': (1, 10),
   'min_samples_split': (2, 20),
   'max_features': (0.3, 1.0),
   'bootstrap': [True],
   'max_samples': (0.6, 1.0)
}

# 4. Initialize the Model and the Optimizer
rf = RandomForestRegressor(random_state=42)
cv_strategy = KFold(n_splits=5, shuffle=True, random_state=42)

# This sets up the 50 trials 
bayes_search = BayesSearchCV(
    estimator=rf,
    search_spaces=search_space,
    n_iter=50, 
    cv=cv_strategy,
    n_jobs=-1,          
    scoring='r2',
    verbose=1           
)

print("--- Starting Step 1.3.4: Bayesian Optimization (50 Trials) ---")

bayes_search.fit(X, y)

# 5. Saves the Best Model
best_model = bayes_search.best_estimator_
joblib.dump(best_model, 'best_qatar_rfr_model.pkl')

print("\n" + "="*30)
print("OPTIMIZATION COMPLETE!")
print(f"Best R2 achieved: {bayes_search.best_score_:.4f}")
print(f"Best Parameters: {bayes_search.best_params_}")
print("="*30)
print("The 'best_qatar_rfr_model.pkl' file has been saved to your folder.")
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
import joblib
import os
from datetime import datetime, timedelta

def process_and_train():
    # 1. Load Data
    print("Loading data...")
    df = pd.read_csv('supply_chain_data.csv')
    TARGET = 'product_wg_ton'

    # 2. Imputation and cleaning
    df['wh_est_year_was_missing'] = df['wh_est_year'].isnull().astype(int)
    for col in ['workers_num', 'wh_est_year']:
        df[col] = df[col].fillna(df[col].median())
    df['approved_wh_govt_certificate'] = df['approved_wh_govt_certificate'].fillna('missing')
    
    # Handle leakage as per notebook
    if 'storage_issue_reported_l3m' in df.columns:
        df = df.drop(columns=['storage_issue_reported_l3m'])

    # 3. Feature Engineering
    df['wh_age'] = 2024 - df['wh_est_year']
    df['refill_per_worker'] = df['num_refill_req_l3m'] / (df['workers_num'] + 1)
    df['retail_per_distributor'] = df['retail_shop_num'] / (df['distributor_num'] + 1)
    df['total_ops_issues'] = df['transport_issue_l1y'] + df['wh_breakdown_l3m']

    id_cols = ['Ware_house_ID', 'WH_Manager_ID']
    cat_cols = [c for c in df.select_dtypes(include='object').columns if c not in id_cols]

    # Save a copy before encoding to keep readable categoricals for the dashboard
    dashboard_df = df.copy()

    # 4. Synthesize Dashboard-specific data
    print("Synthesizing Dashboard Data...")
    
    # Functional Zones
    zones = ['Receiving', 'Picking', 'Staging', 'Packing', 'Shipping']
    # Map randomly but deterministically
    np.random.seed(42)
    dashboard_df['functional_zone'] = np.random.choice(zones, size=len(dashboard_df))
    
    # DateTime & Shift (simulate last 30 days)
    end_date = datetime.now()
    start_date = end_date - timedelta(days=30)
    
    def random_dates(start, end, n):
        start_u = start.timestamp()
        end_u = end.timestamp()
        return pd.to_datetime(np.random.uniform(start_u, end_u, n), unit='s').round('h')
        
    dashboard_df['timestamp'] = random_dates(start_date, end_date, len(dashboard_df))
    
    def get_shift(hour):
        if 6 <= hour < 14:
            return 'Morning'
        elif 14 <= hour < 22:
            return 'Afternoon'
        else:
            return 'Night'
            
    dashboard_df['shift'] = dashboard_df['timestamp'].dt.hour.apply(get_shift)
    
    # Calculate some synthetic KPIs matching requirements
    # "Average Fulfillment Time (Hrs)" - create a random distribution between 2 and 24 hours
    dashboard_df['fulfillment_time_hrs'] = np.random.uniform(2, 24, len(dashboard_df))
    
    # Save dashboard data
    dashboard_df.to_csv('dashboard_data.csv', index=False)
    print("Saved dashboard_data.csv")

    # 5. One-Hot Encoding for Model Training
    df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    df_encoded = df_encoded.drop(columns=id_cols + ['wh_est_year'])
    
    bool_cols = df_encoded.select_dtypes(include='bool').columns
    df_encoded[bool_cols] = df_encoded[bool_cols].astype(int)

    # Prepare features and target
    X = df_encoded.drop(columns=[TARGET])
    y = df_encoded[TARGET]

    # Save feature names for inference later
    features = list(X.columns)
    joblib.dump(features, 'model_features.pkl')

    # 6. Train XGBoost Model
    print("Training XGBoost Model...")
    xgb = XGBRegressor(
        n_estimators=500, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=1.0,
        random_state=42, n_jobs=-1, verbosity=0
    )
    xgb.fit(X, y)

    # 7. Save Model
    joblib.dump(xgb, 'model.pkl')
    print("Model saved to model.pkl")

if __name__ == '__main__':
    process_and_train()

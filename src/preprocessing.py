#libraries
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.preprocessing import StandardScaler


def clean_info(filepath: str) -> pd.DataFrame:
    '''Loads the dataset, removes rows with missing values, converts the 'Date' column to datetime, and the 'Sales' column to numeric.'''
    df = pd.read_csv(filepath)

    #Extract letters right before the period (e.g., 'Bsc', 'Msc')
    df['Education_Level'] = df['customer_name'].str.extract(r'([A-Za-z]+)\.')
    # Fill the ones without a degree
    df['Education_Level'] = df['Education_Level'].fillna('No_Degree')
    df = df.drop(columns = ['customer_name'])

    #Transform Dates into Continuous Variables
    df['customer_birthdate'] = pd.to_datetime(df['customer_birthdate'], format = 'mixed')
    df['Age'] = 2024 - df['customer_birthdate'].dt.year
    df['Customer_Tenure'] = 2024 - df['year_first_transaction']
    df = df.drop(columns = ['customer_birthdate', 'year_first_transaction'])
    
    #Feature Engineering
    df['Total_Dependents'] = df['kids_home'] + df['teens_home']
    df = df.drop(columns = ['kids_home', 'teens_home'])

    #Fixing the loyalty card issue: 1 if they have a card, 0 if it is NaN
    df['has_loyalty_card'] = df['loyalty_card_number'].notna().astype(int)
    df = df.drop(columns = ['loyalty_card_number'])
    
    #Handle Missing Values with the median
    numeric_cols = df.select_dtypes(include = ['float64', 'int64']).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    
    # Calculate the median location (roughly the store's location)
    center_lat = df['latitude'].median()
    center_lon = df['longitude'].median()
    # Calculate Euclidean distance from the center
    df['Distance_from_Store'] = np.sqrt((df['latitude'] - center_lat)**2 + (df['longitude'] - center_lon)**2)
    df = df.drop(columns = ['latitude', 'longitude'])
    
    #Fixing outliers and invalid values:
    df['percentage_of_products_bought_promotion'] = df['percentage_of_products_bought_promotion'].clip(lower = 0.0, upper = 1.0)
    df['Customer_Tenure'] = df['Customer_Tenure'].clip(lower = 0.0)
    
    #Capping extreme outliers at the 99th percentile
    cols_to_cap = ['Total_Dependents'] + [col for col in df.columns if 'spend' in col]
    for col in cols_to_cap:
        upper_limit = df[col].quantile(0.99)
        df[col] = df[col].clip(upper = upper_limit)

    #One-Hot Encoding to convert 'Education_Level' and 'customer_gender' into 1s and 0s
    df = pd.get_dummies(df, columns = ['Education_Level', 'customer_gender'], dtype = int)

    return df

def aggregate_basket(filepath: str) -> pd.DataFrame:
    '''Aggregates the customer_basket dataset to one row per customer.'''
    baskets_df = pd.read_csv(filepath)
    
    #Calculate how many items are in each basket
    baskets_df['Basket_Size'] = baskets_df['list_of_goods'].apply(lambda x: str(x).count(',') + 1)
    
    # Aggregate with more features
    aggregated = baskets_df.groupby('customer_id').agg(Total_Transactions = ('invoice_id', 'nunique'), Average_Basket_Size = ('Basket_Size', 'mean'), Max_Basket_Size=('Basket_Size', 'max')).reset_index()
    
    return aggregated

def scaler(df: pd.DataFrame) -> tuple[pd.DataFrame, StandardScaler]:
    '''Scales the features of a dataframe using StandardScaler to ensure all variables carry equal weight for clustering.'''
    scaler = StandardScaler()
    scaled_array = scaler.fit_transform(df)
    scaled_df = pd.DataFrame(scaled_array, columns = df.columns, index = df.index)
    
    return scaled_df, scaler
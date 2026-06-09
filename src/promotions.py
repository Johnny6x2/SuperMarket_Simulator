import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

def find_cluster_rules(basket_df: pd.DataFrame, cluster_customers: list, min_support = 0.05, min_lift = 1.2) -> pd.DataFrame:
    '''Finds association rules for a specific group of customers using the Apriori algorithm.'''
    #Filter baskets to only include those the specified cluster ones
    cluster_baskets = basket_df[basket_df['customer_id'].isin(cluster_customers)]
    if cluster_baskets.empty:
        return pd.DataFrame()
        
    #One-Hot Encoding the baskets for Apriori
    basket_exploded = cluster_baskets.copy()
    basket_exploded['list_of_goods'] = basket_exploded['list_of_goods'].apply(eval) 
    basket_exploded = basket_exploded.explode('list_of_goods')
    
    #Create a matrix: True if item in basket, False if not
    basket_matrix = (basket_exploded.groupby(['invoice_id', 'list_of_goods'])['list_of_goods'].count().unstack().reset_index().fillna(0).set_index('invoice_id'))
    basket_matrix = basket_matrix.map(lambda x: True if x > 0 else False)
    
    #Run Apriori to find frequent itemsets
    frequent_itemsets = apriori(basket_matrix, min_support = min_support, use_colnames = True)
    if frequent_itemsets.empty:
        return pd.DataFrame()
        
    #Generate the Rules
    rules = association_rules(frequent_itemsets, metric = "lift", min_threshold = min_lift)
    rules['antecedents'] = rules['antecedents'].apply(lambda x: list(x)[0])
    rules['consequents'] = rules['consequents'].apply(lambda x: list(x)[0])
    rules = rules.sort_values(['lift', 'confidence'], ascending = [False, False])
    
    return rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']]
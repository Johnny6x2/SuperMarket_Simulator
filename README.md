### Supermarket Customer Segmentation & Campaign Simulator
An interactive Data Science dashboard built with Streamlit that transforms raw supermarket transaction data into highly targeted, mathematically backed marketing campaigns.

> **Academic Context:** This project was developed as the final evaluation for **Machine Learning 2**. It demonstrates the end-to-end application of unsupervised machine learning to solve a realistic retail business problem.
>
> **Project Authors:**
> * **João Marques** - *20241771*
> * **Juan Mendes** - *20241804*

## The Objective
Modern supermarkets collect massive amounts of data, but raw data doesn't drive sales, actionable insights do. This project moves beyond static reporting by providing an interactive dashboard for marketing teams to explore customer personas and deploy targeted cross-selling campaigns based on real purchasing behavior.

## App Features
This Streamlit dashboard is divided into three actionable sections:
1. **System Overview:** A high-level look at the underlying dataset and the machine learning pipeline.
2. **Interactive Customer Profiles:** Visual breakdowns of our 7 distinct customer segments, allowing stakeholders to compare spending habits across categories (Hygiene, Electronics, Vegetables, etc.) using logarithmic scaling.
3. **Targeted Campaigns (The Recommendation Engine):** An interactive tool that surfaces the highest-converting product pairings for specific demographics, allowing marketing teams to design data-driven bundle deals and coupon triggers.

## The Data Science Engine
Under the hood, this application is powered by a unsupervised machine learning pipeline:

* **1. K-Means Clustering (Customer Segmentation):** Using `scikit-learn`, the customer base was segmented into **7 distinct profiles** based on their scaled lifetime spend, visit frequency, and shopping hours. Highlights include:
  * *The Grocery Whales:* Massive bulk spenders.
  * *The Tech & Evening Singles:* High electronics/alcohol spend after 5:00 PM.
  * *The High-Risk Budget Shoppers:* Highly price-sensitive with high complaint rates.
* **2. Apriori Algorithm (Association Rule Mining):** Using `mlxtend`, we processed the individual market baskets for each specific cluster. By filtering for High Lift and Confidence, we isolated the "Golden Rules" of purchasing behaviour unique to each demographi.

## Repository Structure
* `/data` - Contains the raw customer data, the final clustered CSVs, and the exported Apriori rules (`rules_c0.csv` through `rules_c6.csv`).
* `/notebooks` - The Jupyter Notebooks detailing the step-by-step EDA, clustering, and market basket analysis.
* `/src` - Modular, reusable Python scripts containing core logic and functions.
* `README.md` - Project documentation and academic context.
* `app.py` - The main Streamlit application file containing the interactive dashboard.

## How to Run Locally
To run this interactive dashboard on your own machine:

1. Clone this repository.
2. Ensure you have the required dependencies installed:
   ```bash
   pip install pandas scikit-learn mlxtend matplotlib streamlit
3. Navigate to the project directory and run the Streamlit app:
   ```bash
   streamlit run app.py
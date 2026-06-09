import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import altair as alt
import base64

#PAGE CONFIGURATION & THEME
st.set_page_config(page_title = "Supermarket Campaign Simulator", page_icon = "🛒", layout = "wide", initial_sidebar_state = "expanded")

st.markdown("""
<style>
    /* Global Font Settings */
    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
    }
    
    /* Make headers pop with a bright blue */
    h1, h2, h3 {
        color: #64b5f6 !important; 
        font-weight: 700 !important;
    }
    
    /* TAB 1: Custom Styling for the Metrics boxes */
    [data-testid="stMetric"] {
        background-color: rgba(76, 175, 80, 0.1); 
        border-radius: 10px;
        padding: 15px;
        border: 1px solid rgba(76, 175, 80, 0.3);
    }

    /* Target the Tabs to make them bigger and bold */
    button[data-baseweb="tab"] {
        font-weight: bold !important;
        font-size: 1.1rem !important;
    }

    /* Upgrade the blue 'st.info' Description Box in Tab 2 */
    div[data-testid="stNotification"] {
        background-color: rgba(30, 136, 229, 0.1);
        border-left: 5px solid #64b5f6 !important;
        border-radius: 5px;
        padding: 15px;
    }

    /* Upgrade the Dropdown Menu (Selectbox) */
    div[data-baseweb="select"] > div {
        background-color: #1e1e2e; /* Sleek dark background */
        border: 1px solid #4a4a6a;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html = True)

#DATA LOADING (Cached for performance)
@st.cache_data
def load_clusters():
    try:
        #Load the cluster labels generated from the notebook
        clusters_df = pd.read_csv('data/final_clusters.csv')
        
        #Load the actual spending data to power the charts
        try:
            spending_df = pd.read_csv('data/customer_info.csv')
            
            #Merge them together so the app knows which cluster spent what
            df_combined = pd.merge(spending_df, clusters_df, on = 'customer_id', how = 'inner')
            return df_combined
            
        except FileNotFoundError:
            st.warning("⚠️ Could not find 'data/customer_info.csv' to map spending habits. Please ensure it is in the data folder.")
            return clusters_df
            
    except FileNotFoundError:
        st.error("⚠️ Could not find 'data/final_clusters.csv'. Make sure the app is running from the root project directory.")
        return pd.DataFrame()

@st.cache_data
def load_rules(cluster_id):
    # Load the specific Apriori rules for the selected cluster
    try:
        return pd.read_csv(f'data/rules_c{cluster_id}.csv')
    except FileNotFoundError:
        return pd.DataFrame()

#CLUSTER METADATA & INSIGHTS
CLUSTER_INFO = {
    0: {"name": "The Grocery Whales",
        "description": "Wealthy, large families or local restaurant owners who use the store as a primary wholesale supplier.",
        "actions": ["Implement a 'Bulk Buyer' loyalty tier offering percentage-based discounts for massive basket sizes.", 
                    "Cross-merchandise premium alcohol/wine directly adjacent to the fresh meat and seafood counters."]},
    1: {"name": "The Baseline Core",
        "description": "The standard, stable midday shopper. Their spending is perfectly balanced and moderate across all categories.",
        "actions": ["Implement 'Midday Restock' bundle deals pairing staple pantry items with standard household goods.", 
                    "Trigger digital coupons at 11:30 AM to capture attention before their typical store visit."]},
    2: {"name": "The Premium Core",
        "description": "The most valuable tier of standard midday shoppers with significantly higher budgets for groceries and electronics.",
        "actions": ["Implement a 'Premium Upgrade' strategy, placing high-margin organic/artisan variants next to standard items.", 
                    "Introduce an 'Electronics & Entertainment' loyalty reward trigger for midday runs."]},
    3: {"name": "The Protein-Focused Core",
        "description": "Midday shoppers whose spending heavily indexes on meat and protein-dense products.",
        "actions": ["Implement a localized 'Grill Master' endcap with marinades and spices adjacent to meat cuts.", 
                    "Deploy targeted midday digital coupons offering discounts on fresh produce when high-value meat is carted."]},
    4: {"name": "The Healthy/Produce Shoppers",
        "description": "Midday shoppers who are highly selective about fresh food and actively shop around for the best produce.",
        "actions": ["Implement a 'Fresh & Local' loyalty campaign offering personalized discounts on organic goods.", 
                    "Increase targeted marketing for fresh produce arrivals on weekend mornings."]},
    5: {"name": "The High-Risk Budget Shoppers",
        "description": "Highly price-sensitive shoppers with the lowest overall spend and the highest rate of customer complaints.",
        "actions": ["Implement aggressive 'Extreme Value' campaigns or BOGO deals on basic staples to rebuild price-trust.", 
                    "Deploy an automated 'Win-Back' digital coupon (e.g., $5 off $25) to incentivize a return visit."]},
    6: {"name": "The Tech & Evening Singles",
        "description": "Single, working professionals who visit after 5:30 PM, buying expensive electronics, alcohol, and hygiene products.",
        "actions": ["Implement a high-margin 'Grab & Go' strategy, placing premium hygiene products near the electronics aisle.", 
                    "Deploy 'After-Work' push notifications at 5:00 PM offering deals on premium alcohol or ready-to-eat meals."]}}

#MAIN APP LAYOUT
st.title("🛒 Supermarket Customer Segmentation & Campaign Simulator")
st.markdown("Welcome to the interactive marketing dashboard. Use the tabs below to explore our customer segments and deploy targeted, mathematically-backed campaigns based on real purchasing behaviour.")

#Load the data
df_clusters = load_clusters()

if not df_clusters.empty:
    #Create the 3 main tabs
    tab1, tab2, tab3 = st.tabs(["📊 System Overview", "👥 Interactive Customer Profiles", "🎯 Targeted Campaigns"])

    #TAB 1: SYSTEM OVERVIEW
    with tab1:
        st.header("📊 Total System Health")
        st.markdown("A macro-level view of customer intelligence pipeline.")
        
        #Describe what metrics mean
        m1, m2, m3 = st.columns([2, 1, 1.5]) #Give columns specific width ratio
        with m1:
            st.metric(label = "Total Customers Analyzed", value = f"{len(df_clusters):,}", help = "The unique number of customer IDs across all transaction history.")
        with m2:
            st.metric(label = "Identified Behavioral Segments", value = "7")
        with m3:
            # Maybe add avg spend as another metric for tab 1 health? (Assuming you calculated it in clustering)
            # st.metric(label="Average Customer Annual Spend", value=f"${df_clusters['Average Spend'].mean():,.2f}")
            pass # Skipping for now if not available

        st.markdown("---")
        
        st.subheader("Population per Segment (Interactive)")
        st.markdown("*Use the tooltips (hover) on the bars to see exact counts.*")
        
        #Interactive Altair Bar Chart
        #Count customers per cluster
        cluster_counts = df_clusters['Cluster'].value_counts().reset_index()
        cluster_counts.columns = ['Segment ID', 'Customer Count']
        
        #Map IDs back to full names from CLUSTER_INFO for chart labels
        cluster_counts['Segment Name'] = cluster_counts['Segment ID'].map(lambda x: CLUSTER_INFO[x]['name'])
        cluster_counts = cluster_counts.sort_values(by = 'Segment ID')
        
        base = alt.Chart(cluster_counts).encode(
            x = alt.X('Segment Name', sort = 'ascending', title = 'Customer Persona Segment'),
            y = alt.Y('Customer Count', title = 'Population (Count)'),
            tooltip = ['Segment ID', 'Segment Name', 'Customer Count'] #Hover details
        ).properties(height = 400, width = 'container')
        
        chart = base.mark_bar(color = '#43a047').interactive()
        st.altair_chart(chart, use_container_width = True)


    #TAB 2: CUSTOMER PROFILES
    with tab2:
        st.header("👥 Profile Explorer")
        st.markdown("Analyze the unique purchasing behaviors, average spending habits and core characteristics of each identified customer segment.")
        
        #Professional Dropdown
        selected_cluster_profile = st.selectbox("Select a Customer Segment to Explore:", options = list(CLUSTER_INFO.keys()), format_func = lambda x: f"Cluster {x}: {CLUSTER_INFO[x]['name']}", index = 0)
        
        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown(f"### Persona: **{CLUSTER_INFO[selected_cluster_profile]['name']}**")
            st.info(f"Description: {CLUSTER_INFO[selected_cluster_profile]['description']}")
        
        with col2:
            st.markdown("### Average Spending Profile (Logarithmic Scale)")
            
            #Interactive Altair Chart
            cluster_data = df_clusters[df_clusters['Cluster'] == selected_cluster_profile]
            numeric_cols = cluster_data.select_dtypes(include = [np.number]).columns.tolist()
            spend_cols = [c for c in numeric_cols if 'spend' in c.lower()]
            
            if spend_cols:
                #Group and get means per spending category
                mean_spend = cluster_data[spend_cols].mean().reset_index()
                mean_spend.columns = ['Spending Category', 'Average Value']
        
                #Make the minimum 1 so log10(1) = 0
                mean_spend['Average Value'] = mean_spend['Average Value'].apply(lambda x: x if x > 0 else 1.0)
        
                #Pre-calculate the log strictly in Pandas
                mean_spend['Log Value'] = np.log10(mean_spend['Average Value'])
        
                #Draw a standard bar chart, but use the Tooltip to show the REAL amount
                chart_log = alt.Chart(mean_spend).mark_bar(color = '#1e88e5').encode(
                        x = alt.X('Spending Category:N', sort = '-y', title = 'Product Category'),
                        y = alt.Y('Log Value:Q', title = 'Spend Level (Log10)'),
                        tooltip = [alt.Tooltip('Spending Category:N', title = 'Category'),
                        alt.Tooltip('Average Value:Q', title = 'Actual Spend', format=',.2f')]).properties(height = 400).interactive()
        
                st.altair_chart(chart_log, use_container_width = True)

            else:
                st.error("Error: Could not identify spending columns for the selected cluster.")


    #TAB 3: TARGETED CAMPAIGNS
    with tab3:
        st.header("🎯 Campaign Simulator & Recommendation Engine")
        st.markdown("""A decision-support tool that combines customer cluster data with the Apriori algorithm's market basket rules to deploy highly targeted scientifically-backed campaigns.""")
        
        #Audience selection dropdown
        selected_cluster_campaign = st.selectbox("Select a Target Audience:", options = list(CLUSTER_INFO.keys()), format_func = lambda x: f"Cluster {x}: {CLUSTER_INFO[x]['name']}", key = "campaign_select", index = 0)
        
        st.markdown("---")
        
        #Improve column usage
        col_rules, col_actions = st.columns([1.8, 1])
        
        with col_rules:
            #Make the header stand out, integrate it with the dropdown
            st.markdown(f"### 🛍️ Statistical Buying Rules for **{CLUSTER_INFO[selected_cluster_campaign]['name']}**")
            
            rules_df = load_rules(selected_cluster_campaign)
            
            if not rules_df.empty:
                #Better table formatting
                rules_df['support'] = rules_df['support'].apply(lambda x: f"{x:.3f}")
                rules_df['confidence'] = rules_df['confidence'].apply(lambda x: f"{x:.3f}")
                rules_df['lift'] = rules_df['lift'].apply(lambda x: f"{x:.2f}")
                
                #Display dataframe with custom row styling possible in modern streamlit. Just use simple for now.
                st.dataframe(rules_df, use_container_width = True, hide_index = True)
            else:
                #Improve the user message
                st.info("💡 Insight: Our algorithm found that this cluster has highly varied, diverse everyday baskets. This makes it difficult to detect highly reliable rules, suggesting that broad household promotions may work best rather than niche pairings.")
                
        with col_actions:
            st.subheader("💡 Deployment Strategy")
            #Present cluster description and strategies professionally
            with st.container():
                st.markdown(f"**Segment Overview:** {CLUSTER_INFO[selected_cluster_campaign]['description']}")
                
                st.markdown("#### Key Campaign Targets:")
                for action in CLUSTER_INFO[selected_cluster_campaign]['actions']:
                    #Use markdown blocks like subheaders within action list if appropriate
                    st.markdown(f"🟢 {action}")
"""Customer Support Data Analysis

Converted from the supplied Google Colab notebook.
Keep Customer_support_data.csv in the same folder as this script.
Install dependencies with: pip install -r requirements.txt
Run with: python customer_support_analysis.py
"""

from pathlib import Path
import warnings

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 100)

# Load the dataset from the same directory as this script.
DATA_FILE = Path(__file__).resolve().parent / "Customer_support_data.csv"
if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_FILE}. Place Customer_support_data.csv "
        "in the same folder as this script."
    )

df = pd.read_csv(DATA_FILE)
print("Dataset loaded successfully!")


# ===== Notebook code cell 5 =====
# Check dataset dimensions

print("Number of Rows:", df.shape[0])
print("Number of Columns:", df.shape[1])

# Display column names
print("\nColumn Names:")
print(df.columns.tolist())


# ===== Notebook code cell 6 =====
# Understanding the dataset structure

df.info()


# ===== Notebook code cell 7 =====
# Display first 10 records

df.head(10)


# ===== Notebook code cell 8 =====
# Statistical summary of numerical columns

df.describe()


# ===== Notebook code cell 9 =====
# Statistical summary of categorical columns

df.describe(include='object')


# ===== Notebook code cell 10 =====
df.info()


# ===== Notebook code cell 11 =====
# Check missing values in each column

missing_values = pd.DataFrame({
    'Missing Values': df.isnull().sum(),
    'Percentage': (df.isnull().sum() / len(df)) * 100
})

# Sort columns by missing values
missing_values = missing_values.sort_values(
    by='Missing Values',
    ascending=False
)

missing_values


# ===== Notebook code cell 12 =====
# Visualize missing values

plt.figure(figsize=(14, 6))

missing_values['Missing Values'].plot(
    kind='bar',
    color='coral'
)

plt.title('Missing Values in Customer Support Dataset',
          fontsize=16)

plt.xlabel('Columns')
plt.ylabel('Number of Missing Values')

plt.xticks(rotation=75)
plt.tight_layout()
plt.show()


# ===== Notebook code cell 13 =====
# Check duplicate records

print("Total Duplicate Rows:", df.duplicated().sum())

# Check duplicate unique IDs
print("Duplicate Unique IDs:", df['Unique id'].duplicated().sum())


# ===== Notebook code cell 15 =====
# Display sample records from columns with missing values

columns_to_check = [
    'Customer Remarks',
    'Order_id',
    'order_date_time',
    'Customer_City',
    'Product_category',
    'Item_price',
    'connected_handling_time'
]

df[columns_to_check].head(15)


# ===== Notebook code cell 16 =====
# Check CSAT Score distribution

print("CSAT Score Counts:")
print(df['CSAT Score'].value_counts().sort_index())

print("\nCSAT Score Percentages:")
print(
    df['CSAT Score'].value_counts(normalize=True).sort_index() * 100
)


# ===== Notebook code cell 17 =====
plt.figure(figsize=(9, 5))

sns.countplot(
    data=df,
    x='CSAT Score'
)
# display the customer satisfction core using bar graph
plt.title('Distribution of Customer Satisfaction Scores')
plt.xlabel('CSAT Score')
plt.ylabel('Number of Customer Interactions')

plt.show()


# ===== Notebook code cell 21 =====
# --------------------------------------------------
# 5.2 CUSTOMER SUPPORT CHANNEL DISTRIBUTION
# --------------------------------------------------

# Calculate the number of interactions for each channel
channel_counts = df['channel_name'].value_counts()

# Display channel-wise interaction counts
print("Customer Support Channel Distribution:\n")
print(channel_counts)

# Calculate percentage distribution of each channel
channel_percentage = (
    df['channel_name'].value_counts(normalize=True) * 100
)

print("\nChannel-wise Percentage Distribution:\n")
print(channel_percentage.round(2))


# ===== Notebook code cell 22 =====
# --------------------------------------------------
# VISUALIZATION: SUPPORT CHANNEL DISTRIBUTION
# --------------------------------------------------

plt.figure(figsize=(10, 6))

# Create a bar chart showing interactions by channel
ax = sns.countplot(
    data=df,
    x='channel_name',
    order=df['channel_name'].value_counts().index
)

# Add count labels above each bar
for container in ax.containers:
    ax.bar_label(container, fmt='%.0f', padding=3)

# Add chart title and axis labels
plt.title(
    'Distribution of Customer Support Channels',
    fontsize=15,
    fontweight='bold'
)

plt.xlabel('Support Channel', fontsize=12)
plt.ylabel('Number of Interactions', fontsize=12)

# Improve chart layout
plt.xticks(rotation=30)
plt.tight_layout()

# Display the chart
plt.show()


# ===== Notebook code cell 24 =====
# --------------------------------------------------
# 5.3 CUSTOMER ISSUE CATEGORY DISTRIBUTION
# --------------------------------------------------

# Count customer interactions for each issue category
category_counts = df['category'].value_counts()

# Display the top 10 categories
top_categories = category_counts.head(10)

print("Top 10 Customer Issue Categories:\n")
print(top_categories)

# Create a horizontal bar chart
plt.figure(figsize=(12, 7))

ax = sns.barplot(
    x=top_categories.values,
    y=top_categories.index
)

# Add interaction counts to the bars
for container in ax.containers:
    ax.bar_label(container, fmt='%.0f', padding=3)

plt.title(
    'Top 10 Customer Support Issue Categories',
    fontsize=15,
    fontweight='bold'
)

plt.xlabel('Number of Customer Interactions')
plt.ylabel('Issue Category')

plt.tight_layout()
plt.show()


# ===== Notebook code cell 26 =====
# --------------------------------------------------
# 5.4 TOP 10 CUSTOMER SUPPORT SUB-CATEGORIES
# --------------------------------------------------

# Count the number of interactions for each sub-category
subcategory_counts = df['Sub-category'].value_counts()

# Select the 10 most frequently reported sub-categories
top_10_subcategories = subcategory_counts.head(10)

# Display the results
print("Top 10 Customer Support Sub-Categories:\n")
print(top_10_subcategories)

# Create a horizontal bar chart
plt.figure(figsize=(12, 7))

ax = sns.barplot(
    x=top_10_subcategories.values,
    y=top_10_subcategories.index
)

# Display values at the end of each bar
for container in ax.containers:
    ax.bar_label(container, fmt='%.0f', padding=3)

# Add chart title and labels
plt.title('Top 10 Customer Support Sub-Categories',
          fontsize=15, fontweight='bold')

plt.xlabel('Number of Interactions')
plt.ylabel('Sub-Category')

plt.tight_layout()
plt.show()


# ===== Notebook code cell 28 =====
# --------------------------------------------------
# 5.5 CUSTOMER SUPPORT CHANNEL DISTRIBUTION
# DONUT CHART
# --------------------------------------------------

# Calculate the number of interactions for each channel
channel_counts = df['channel_name'].value_counts()

# Create a donut chart
plt.figure(figsize=(9, 7))

plt.pie(
    channel_counts.values,
    labels=channel_counts.index,
    autopct='%1.1f%%',
    startangle=90,
    pctdistance=0.80
)

# Add a white circle in the center to create a donut chart
centre_circle = plt.Circle((0, 0), 0.60, fc='white')
plt.gca().add_artist(centre_circle)

plt.title('Customer Support Channel Distribution',
          fontsize=15, fontweight='bold')

plt.tight_layout()
plt.show()


# ===== Notebook code cell 30 =====
# --------------------------------------------------
# 5.6 CSAT SCORE BY SUPPORT CHANNEL
# --------------------------------------------------

# Calculate the average CSAT score for each support channel
csat_by_channel = (
    df.groupby('channel_name')['CSAT Score']
    .mean()
    .sort_values(ascending=False)
)

# Display average satisfaction scores
print("Average CSAT Score by Support Channel:\n")
print(csat_by_channel.round(2))

# Create a bar chart
plt.figure(figsize=(11, 6))

ax = sns.barplot(
    x=csat_by_channel.index,
    y=csat_by_channel.values
)

# Display average scores above the bars
for container in ax.containers:
    ax.bar_label(container, fmt='%.2f', padding=3)

plt.title('Average Customer Satisfaction by Support Channel',
          fontsize=15, fontweight='bold')

plt.xlabel('Support Channel')
plt.ylabel('Average CSAT Score')

# CSAT scores range from 1 to 5
plt.ylim(0, 5)

plt.xticks(rotation=30)
plt.tight_layout()
plt.show()


# ===== Notebook code cell 32 =====
# --------------------------------------------------
# 5.7 AGENT SHIFT DISTRIBUTION
# PIE CHART
# --------------------------------------------------

# Count interactions handled during each agent shift
shift_counts = df['Agent Shift'].value_counts()

# Display shift-wise interaction counts
print("Customer Interactions by Agent Shift:\n")
print(shift_counts)

# Create a pie chart
plt.figure(figsize=(9, 7))

plt.pie(
    shift_counts.values,
    labels=shift_counts.index,
    autopct='%1.1f%%',
    startangle=90,
    explode=[0.03] * len(shift_counts)
)

plt.title('Distribution of Customer Interactions by Agent Shift',
          fontsize=15, fontweight='bold')

plt.tight_layout()
plt.show()


# ===== Notebook code cell 34 =====
# --------------------------------------------------
# 5.8 CORRELATION HEATMAP
# --------------------------------------------------

# Select numerical columns from the dataset
numeric_df = df.select_dtypes(include=np.number)

# Calculate correlation between numerical variables
correlation_matrix = numeric_df.corr()

# Create a heatmap
plt.figure(figsize=(12, 8))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap='coolwarm',
    fmt='.2f',
    linewidths=0.5
)

plt.title('Correlation Heatmap of Numerical Variables',
          fontsize=15, fontweight='bold')

plt.tight_layout()
plt.show()


# ===== Notebook code cell 36 =====
# --------------------------------------------------
# 5.9 CUSTOMER INTERACTION TRENDS OVER TIME
# LINE CHART
# --------------------------------------------------

# Convert the issue reporting date into datetime format
df['Issue_reported at'] = pd.to_datetime(
    df['Issue_reported at'],
    errors='coerce'
)

# Extract month and year from the reporting date
df['Issue Month'] = df['Issue_reported at'].dt.to_period('M')

# Group customer interactions by month
monthly_interactions = (
    df.groupby('Issue Month')
    .size()
    .sort_index()
)

# Display monthly interaction counts
print("Monthly Customer Support Interactions:\n")
print(monthly_interactions)

# Create a line chart
plt.figure(figsize=(14, 6))

plt.plot(
    monthly_interactions.index.astype(str),
    monthly_interactions.values,
    marker='o',
    linewidth=2
)

# Add chart title and labels
plt.title(
    'Monthly Customer Support Interaction Trends',
    fontsize=15,
    fontweight='bold'
)

plt.xlabel('Month')
plt.ylabel('Number of Customer Interactions')

# Improve chart readability
plt.xticks(rotation=45)
plt.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()


# ===== Notebook code cell 38 =====
# --------------------------------------------------
# 5.10 CUSTOMER SATISFACTION BY ISSUE CATEGORY
# --------------------------------------------------

# Calculate average CSAT score and total interactions
# for each customer support category

category_csat = df.groupby('category').agg(
    Average_CSAT=('CSAT Score', 'mean'),
    Total_Interactions=('CSAT Score', 'count')
)

# Sort categories by average satisfaction score
category_csat = category_csat.sort_values(
    by='Average_CSAT',
    ascending=True
)

# Display the results
print("Customer Satisfaction by Issue Category:\n")

display(category_csat.round(2))

# Create a horizontal bar chart
plt.figure(figsize=(12, 7))

ax = sns.barplot(
    data=category_csat.reset_index(),
    x='Average_CSAT',
    y='category'
)

# Display average CSAT scores on the bars
for container in ax.containers:
    ax.bar_label(container, fmt='%.2f', padding=3)

# Add chart title and labels
plt.title(
    'Average Customer Satisfaction by Issue Category',
    fontsize=15,
    fontweight='bold'
)

plt.xlabel('Average CSAT Score')
plt.ylabel('Customer Support Category')

# CSAT score ranges from 1 to 5
plt.xlim(0, 5)

plt.tight_layout()
plt.show()


# ===== Notebook code cell 40 =====
# --------------------------------------------------
# 5.11 AGENT PERFORMANCE ANALYSIS
# --------------------------------------------------

# Group the dataset by agent name
# Calculate interaction count and average CSAT score

agent_performance = df.groupby('Agent_name').agg(
    Total_Interactions=('Unique id', 'count'),
    Average_CSAT=('CSAT Score', 'mean')
)

# Sort agents by the number of interactions
agent_performance = agent_performance.sort_values(
    by='Total_Interactions',
    ascending=False
)

# Display the top 10 agents
print("Top 10 Agents by Customer Interaction Volume:\n")

display(agent_performance.head(10).round(2))

# Select the top 10 agents for visualization
top_agents = agent_performance.head(10).reset_index()

# Create a horizontal bar chart
plt.figure(figsize=(12, 7))

sns.barplot(
    data=top_agents,
    x='Total_Interactions',
    y='Agent_name'
)

plt.title(
    'Top 10 Agents by Customer Interaction Volume',
    fontsize=15,
    fontweight='bold'
)

plt.xlabel('Total Customer Interactions')
plt.ylabel('Agent Name')

plt.tight_layout()
plt.show()


# ===== Notebook code cell 42 =====
# --------------------------------------------------
# 5.12 CUSTOMER SATISFACTION BY AGENT TENURE
# --------------------------------------------------

# Calculate average CSAT score for each tenure group
tenure_csat = df.groupby('Tenure Bucket')['CSAT Score'].mean()

# Display the results
print("Average CSAT by Agent Tenure:")
display(tenure_csat.round(2))

# Create a bar chart
plt.figure(figsize=(10, 6))

sns.barplot(
    x=tenure_csat.index,
    y=tenure_csat.values
)

plt.title(
    'Average Customer Satisfaction by Agent Tenure',
    fontsize=14,
    fontweight='bold'
)

plt.xlabel('Agent Tenure')
plt.ylabel('Average CSAT Score')

plt.ylim(0, 5)
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()


# ===== Notebook code cell 43 =====
# Display all dataset columns and their data types

display(pd.DataFrame({
    'Column Name': df.columns,
    'Data Type': df.dtypes.astype(str).values,
    'Missing Values': df.isnull().sum().values
}))


# ===== Notebook code cell 44 =====
# --------------------------------------------------
# 5.14 ISSUE RESPONSE STATUS ANALYSIS
# --------------------------------------------------

# Convert response dates into datetime format
response_date = pd.to_datetime(
    df['issue_responded'],
    errors='coerce'
)

# Categorize interactions based on response availability
df['Response_Status'] = np.where(
    response_date.notna(),
    'Responded',
    'Not Responded'
)

# Count each response category
response_counts = df['Response_Status'].value_counts()

# Calculate percentage distribution
response_percentage = (
    response_counts / len(df) * 100
)

# Display the results
print("Customer Issue Response Summary:\n")
display(response_counts)

print("\nResponse Percentage:\n")
display(response_percentage.round(2))


# ===== Notebook code cell 46 =====
# --------------------------------------------------
# VISUALIZATION: CUSTOMER ISSUE RESPONSE STATUS
# --------------------------------------------------

# Set the chart size
plt.figure(figsize=(9, 6))

# Create a pie chart
plt.pie(
    response_counts,
    labels=response_counts.index,
    autopct='%1.1f%%',
    startangle=90,
    explode=(0.05, 0),
    textprops={'fontsize': 12},
    wedgeprops={'edgecolor': 'white', 'linewidth': 2}
)

# Add chart title
plt.title(
    'Customer Issue Response Status Distribution',
    fontsize=15,
    fontweight='bold'
)

# Keep the pie chart circular
plt.axis('equal')

plt.tight_layout()
plt.show()


# ===== Notebook code cell 49 =====
# --------------------------------------------------
# 5.15 CUSTOMER SATISFACTION VS RESPONSE STATUS
# --------------------------------------------------

# Calculate average CSAT score for each response status
response_csat = df.groupby('Response_Status').agg(
    Average_CSAT=('CSAT Score', 'mean'),
    Total_Interactions=('Unique id', 'count')
)

# Display the results
print("Customer Satisfaction by Response Status:\n")

display(response_csat.round(2))


# ===== Notebook code cell 50 =====
# --------------------------------------------------
# VISUALIZATION: CSAT VS RESPONSE STATUS
# --------------------------------------------------

plt.figure(figsize=(9, 6))

# Create a bar chart to compare average CSAT scores
ax = sns.barplot(
    data=response_csat.reset_index(),
    x='Response_Status',
    y='Average_CSAT'
)

# Display values above the bars
for container in ax.containers:
    ax.bar_label(container, fmt='%.2f', padding=3)

plt.title(
    'Average Customer Satisfaction by Response Status',
    fontsize=14,
    fontweight='bold'
)

plt.xlabel('Issue Response Status')
plt.ylabel('Average CSAT Score')

plt.ylim(0, 5)

plt.tight_layout()
plt.show()


# ===== Notebook code cell 53 =====
# --------------------------------------------------
# 5.16 CUSTOMER SUPPORT RESPONSE TIME ANALYSIS
# --------------------------------------------------

# Convert issue reporting and response columns into datetime format
df['Issue_Reported_Date'] = pd.to_datetime(
    df['Issue_reported at'],
    errors='coerce'
)

df['Issue_Response_Date'] = pd.to_datetime(
    df['issue_responded'],
    errors='coerce'
)

# Calculate the time difference between issue reporting and response
df['Response_Time'] = (
    df['Issue_Response_Date'] - df['Issue_Reported_Date']
)

# Convert response time into minutes
df['Response_Time_Minutes'] = (
    df['Response_Time'].dt.total_seconds() / 60
)

# Exclude missing and negative response times
valid_response_times = df[
    df['Response_Time_Minutes'].notna() &
    (df['Response_Time_Minutes'] >= 0)
].copy()

# Display response time statistics
print("Customer Support Response Time Statistics:\n")

display(
    valid_response_times['Response_Time_Minutes']
    .describe()
    .round(2)
)

# Display the number of valid and excluded records
print("\nValid Response Time Records:",
      len(valid_response_times))

print("Records with Missing or Negative Response Time:",
      len(df) - len(valid_response_times))


# ===== Notebook code cell 54 =====
# --------------------------------------------------
# VISUALIZATION: RESPONSE TIME DISTRIBUTION
# --------------------------------------------------

# Calculate the 95th percentile to reduce the effect
# of extreme values on the visualization
upper_limit = valid_response_times[
    'Response_Time_Minutes'
].quantile(0.95)

# Select response times within the 95th percentile
response_time_plot = valid_response_times[
    valid_response_times['Response_Time_Minutes'] <= upper_limit
]

# Create a histogram
plt.figure(figsize=(11, 6))

sns.histplot(
    data=response_time_plot,
    x='Response_Time_Minutes',
    bins=30,
    kde=True
)

plt.title(
    'Distribution of Customer Support Response Time',
    fontsize=15,
    fontweight='bold'
)

plt.xlabel('Response Time (Minutes)')
plt.ylabel('Number of Customer Interactions')

plt.tight_layout()
plt.show()

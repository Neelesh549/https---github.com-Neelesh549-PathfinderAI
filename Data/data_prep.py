import pandas as pd
import os

# --- Setup: Create a dummy dataset to make the script runnable ---
# Define the directory and filename in variables to ensure consistency
data_dir = 'Data'
file_name = 'Data_Science_Jobs_in_India.csv'
file_path = os.path.join(data_dir, file_name)

# Create a 'data' directory if it doesn't exist
if not os.path.exists(data_dir):
    os.makedirs(data_dir)

# Create a sample DataFrame
data = {
    'Job Title': [
        'Data Scientist', 'Data Analyst', 'Machine Learning Engineer',
        'Business Analyst', 'Data Engineer', 'Senior Data Analyst',
        None, # Missing Job Title
        'BI Developer'
    ],
    'Job Description': [
        'We are looking for a data scientist to analyze large amounts of raw information to find patterns that will help improve our company. We will rely on you to build data products to extract valuable business insights.',
        'A data analyst interprets data and turns it into information which can offer ways to improve a business, thus affecting business decisions. Data analysts gather information from various sources and interpret patterns and trends.',
        'As a Machine Learning Engineer, you will be responsible for designing and implementing machine learning models and algorithms. You will work with large datasets to create predictive solutions.',
        'This role requires analyzing business processes, identifying needs, and recommending solutions to business problems. Strong analytical and communication skills are essential.',
        'Data Engineers are responsible for finding trends in data sets and developing algorithms to help make raw data more useful to the enterprise. This role requires a significant set of technical skills.',
        'This is a great role.', # Description too short
        'The job involves analyzing market trends and providing insights.',
        None # Missing Job Description
    ],
    'Salary': [
        '120000', '75000', '150000', '80000', '130000', '95000', '70000', '85000'
    ]
}
sample_df = pd.DataFrame(data)

# Save the sample DataFrame to a CSV file USING THE VARIABLE
sample_df.to_csv(file_path)
print(f"Created a sample dataset at '{file_path}' for demonstration.\n")
# --- End of Setup ---


# --- Why this step? ---
# We load the dataset and immediately inspect its structure (columns, data types, null values)
# to understand what we're working with.
print("Loading dataset...")
# Make sure to use the correct filename you downloaded
# We now read from the exact same path we just created
df = pd.read_csv(file_path, index_col=0)

print("\nInitial dataset info:")
df.info()

# --- Why this step? ---
# We select only the columns essential for our recommendation engine:
# 'Job Title' is what we recommend.
# 'Job Description' is what our model will analyze to find a match.
# This reduces memory usage and processing time.
df_cleaned = df[['Job Title', 'Job Description']].copy()

# --- Why this step? ---
# The model cannot work with missing data. We check for and remove any rows
# where the title or description is missing, as they are useless to us.
print(f"\nMissing values before cleaning:\n{df_cleaned.isnull().sum()}")
df_cleaned.dropna(subset=['Job Title', 'Job Description'], inplace=True)
print(f"\nMissing values after cleaning:\n{df_cleaned.isnull().sum()}")

# --- Why this step? ---
# Sometimes descriptions are very short and don't provide enough information
# for the model to make a meaningful match. We remove jobs with descriptions
# shorter than 50 characters.
df_cleaned = df_cleaned[df_cleaned['Job Description'].str.len() > 50]

# --- Why this step? ---
# We save our clean data to a new CSV. This is a crucial practice.
# We don't modify the original raw data. The pre-processing is a separate,
# repeatable step. Our AI model will only ever use this clean file.
cleaned_file_path = os.path.join(data_dir, 'jobs_cleaned.csv')
df_cleaned.to_csv(cleaned_file_path, index=False)

print(f"\nData cleaning complete. Saved {len(df_cleaned)} rows to {cleaned_file_path}")

# --- Verification Step ---
# Let's check the contents of the new file to see the result.
print(f"\n--- Contents of the cleaned data ({cleaned_file_path}) ---")
cleaned_data = pd.read_csv(cleaned_file_path)
print(cleaned_data)
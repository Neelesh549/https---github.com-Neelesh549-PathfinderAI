import pandas as pd
from sentence_transformers import SentenceTransformer
import pickle

# --- Why this step? ---
# We load the 'all-MiniLM-L6-v2' model. It's a "Sentence-BERT" model that is
# excellent at understanding the semantic meaning of text and is very fast.
# It will convert our text descriptions into 384-dimensional numerical vectors.
print("Loading pre-trained model...")
model = SentenceTransformer('all-MiniLM-L6-v2')

# --- Why this step? ---
# We load the clean data we prepared in Phase 1.
print("Loading cleaned dataset...")
df = pd.read_csv('Data/jobs_cleaned.csv')

# --- Why this step? ---
# This is the core of the pre-computation. We take the 'Job Description' column
# and pass it to the model's encode function. This will process all descriptions
# and output a list of vectors (embeddings). This step might take a few minutes.
print("Encoding job descriptions... (This may take a while)")
job_embeddings = model.encode(df['Job Description'].tolist(), show_progress_bar=True)

# --- Why this step? ---
# We save the computed embeddings to a file using 'pickle'. Pickle is a Python
# library for serializing Python objects. This allows us to easily load our
# pre-computed vectors back into memory later in our API without re-calculating them.
print("Saving embeddings to file...")
with open('model/job_embeddings.pkl', 'wb') as f:
    pickle.dump(job_embeddings, f)

print("Embeddings created and saved successfully!")
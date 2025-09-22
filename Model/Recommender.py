import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import numpy as np

class CareerRecommender:
    def __init__(self):
        # --- Why this step? ---
        # When the recommender is initialized, it immediately loads all the
        # necessary assets: the AI model, the pre-computed job embeddings,
        # and the job data itself. This way, it's ready to make predictions instantly.
        print("Initializing recommender...")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.df = pd.read_csv('data/jobs_cleaned.csv')
        
        with open('model/job_embeddings.pkl', 'rb') as f:
            self.job_embeddings = pickle.load(f)
        print("Recommender initialized.")

    def get_recommendations(self, user_input, top_n=5):
        # --- Why this step? ---
        # 1. We encode the user's free-text input into the same vector space as our jobs.
        user_embedding = self.model.encode([user_input])

        # --- Why this step? ---
        # 2. We use cosine similarity to calculate the similarity score between the user's
        # vector and ALL of the job vectors. It's fast and efficient for this task.
        # The result is a score from 0 to 1 for each job.
        similarities = cosine_similarity(user_embedding, self.job_embeddings)[0]

        # --- Why this step? ---
        # 3. We get the indices of the top 'n' most similar jobs. 'np.argsort' gives us
        # the indices that would sort the array, and we take the last 'top_n' in reverse.
        top_indices = np.argsort(similarities)[-top_n:][::-1]

        # --- Why this step? ---
        # 4. We retrieve the actual job data (title, description) using the indices
        # and format it nicely into a list of dictionaries for our API to return.
        recommendations = []
        for index in top_indices:
            recommendation = {
                "Job Title": self.df.iloc[index]['Job Title'],
                "Similarity Score": round(float(similarities[index]), 2),
                "Job Description": self.df.iloc[index]['Job Description'][:250] + "..." # Snippet
            }
            recommendations.append(recommendation)
            
        return recommendations

# --- Why this step? ---
# This 'if' block allows us to test the recommender directly from the command line
# without needing to run the full web server. It's great for debugging.
if __name__ == '__main__':
    recommender = CareerRecommender()
    test_input = "I am skilled in python, machine learning, and data analysis. I enjoy building predictive models."
    recommendations = recommender.get_recommendations(test_input)
    print("\n--- Test Recommendations ---")
    for rec in recommendations:
        print(f"Title: {rec['Job Title']} (Score: {rec['Similarity Score']})")
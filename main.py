from fastapi import FastAPI
from pydantic import BaseModel
from Model.Recommender import CareerRecommender
from fastapi.middleware.cors import CORSMiddleware # Import CORS Middleware

# --- Why this step? ---
# We create an instance of the FastAPI application. This is the core of our backend.
app = FastAPI(title="Pathfinder AI API")

# --- Why this step? --- [IMPORTANT FOR CONNECTING FRONTEND]
# This middleware allows your React frontend (running on a different port, e.g., 3000)
# to make requests to your backend (running on port 8000). Without this, your
# browser will block the requests due to security policies (CORS policy).
origins = [
    "http://localhost:3000",  # The address of your React frontend
    "localhost:3000" # Sometimes needed without the http protocol
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Why this step? ---
# We create an instance of our recommender ONCE when the server starts.
# This loads the model into memory and makes it ready for requests.
# This is efficient as we don't reload the model for every user request.
recommender = CareerRecommender()

# --- Why this step? ---
# Pydantic models define the expected structure and data types of your API's
# input. If a request doesn't match this structure, FastAPI automatically
# returns a helpful error. This ensures data integrity.
class UserInput(BaseModel):
    text: str

# --- Why this step? ---
# This defines your API's root endpoint. It's a simple GET request
# to check if the server is running. A "health check".
@app.get("/")
def read_root():
    return {"status": "API is running"}

# --- Why this step? ---
# This is the main endpoint for our application. It's a POST request
# because the user is sending data (their skills/interests) to the server.
# It takes the UserInput, calls our recommender, and returns the results.
@app.post("/recommend")
def get_recommendations(user_input: UserInput):
    recommendations = recommender.get_recommendations(user_input.text)
    return {"recommendations": recommendations}
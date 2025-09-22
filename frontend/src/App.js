import React, { useState } from 'react';
import axios from 'axios';
import './App.css'; // We'll add some basic styling

function App() {
  const [userInput, setUserInput] = useState('');
  const [recommendations, setRecommendations] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  // --- Why this function? ---
  // This function is called when the user clicks the submit button.
  // It uses 'axios' to send a POST request to our FastAPI backend.
  // The user's input is sent in the request body, matching the Pydantic model.
  const handleSubmit = async (e) => {
    e.preventDefault(); // Prevents page reload on form submission
    setLoading(true);
    setError('');
    setRecommendations([]);

    try {
      // The URL must match where your FastAPI server is running
      const response = await axios.post('http://127.0.0.1:8000/recommend', {
        text: userInput,
      });
      setRecommendations(response.data.recommendations);
    } catch (err) {
      setError('Failed to get recommendations. Is the backend server running?');
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="App">
      <header className="App-header">
        <h1>Pathfinder AI 🚀</h1>
        <p>Enter your skills, interests, or a dream job description to get career recommendations!</p>
      </header>
      
      <main>
        <form onSubmit={handleSubmit}>
          <textarea
            value={userInput}
            onChange={(e) => setUserInput(e.target.value)}
            placeholder="e.g., 'Skilled in Python and SQL for data analysis. Interested in machine learning and cloud technologies like AWS...'"
            rows="5"
          />
          <button type="submit" disabled={loading}>
            {loading ? 'Thinking...' : 'Get Recommendations'}
          </button>
        </form>

        {error && <p className="error">{error}</p>}

        <div className="results">
          {recommendations.map((rec, index) => (
            <div key={index} className="card">
              <h3>{rec['Job Title']}</h3>
              <p className="score">Similarity Score: {rec['Similarity Score']}</p>
              <p className="description">{rec['Job Description']}</p>
            </div>
          ))}
        </div>
      </main>
    </div>
  );
}

export default App;
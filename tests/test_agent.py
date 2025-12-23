import unittest
from unittest.mock import MagicMock, patch
import json
from agent import FilmClassificationAgent

class TestFilmClassificationAgent(unittest.TestCase):

    @patch("agent.vertexai.init")
    @patch("agent.GenerativeModel")
    def test_run_the_matrix(self, mock_generative_model, mock_vertexai_init):
        # Setup mock chat session
        mock_chat = MagicMock()
        mock_model_instance = mock_generative_model.return_value
        mock_model_instance.start_chat.return_value = mock_chat

        # Define the sequence of responses from the model
        # 1. Agent asks for database tool
        response_1 = MagicMock()
        response_1.text = """
Thought: I need to find the video ID for 'The Matrix'.
Action: database_tool
Action Input: The Matrix
"""

        # 2. Agent asks for video analysis tool (after receiving DB observation)
        response_2 = MagicMock()
        response_2.text = """
Thought: I have the video ID 'vid_12345'. Now I need to analyze it.
Action: video_analysis_tool
Action Input: vid_12345
"""

        # 3. Agent gives final answer (after receiving analysis observation)
        response_3 = MagicMock()
        response_3.text = """
Thought: The analysis shows punching, gunfire, and high blood severity. This indicates violence and an R rating.
Final Answer: {"is_violent": true, "age_rating": "R", "reasoning": "High blood severity and gunfire detected."}
"""

        # Set the side_effect for send_message to return these responses in order
        mock_chat.send_message.side_effect = [response_1, response_2, response_3]

        # Initialize agent
        agent = FilmClassificationAgent()

        # Run agent
        query = "Rate the movie 'The Matrix'"
        result = agent.run(query)

        # Verify result
        result_json = json.loads(result)
        self.assertTrue(result_json["is_violent"])
        self.assertEqual(result_json["age_rating"], "R")

        # Verify tool calls happen via the chat interactions
        # We can verify the inputs sent TO the chat.

        # call_args_list captures (args, kwargs) for each call
        calls = mock_chat.send_message.call_args_list

        self.assertEqual(len(calls), 3)

        # 1st call should contain the System Prompt and Query
        self.assertIn("Question: Rate the movie 'The Matrix'", calls[0][0][0])

        # 2nd call should contain the DB Observation
        self.assertIn("Observation:", calls[1][0][0])
        self.assertIn("vid_12345", calls[1][0][0]) # The DB mock returns this ID

        # 3rd call should contain the Analysis Observation
        self.assertIn("Observation:", calls[2][0][0])
        self.assertIn("gunfire", calls[2][0][0]) # The Analysis mock returns this

    @patch("agent.vertexai.init")
    @patch("agent.GenerativeModel")
    def test_run_frozen(self, mock_generative_model, mock_vertexai_init):
         # Setup mock chat session
        mock_chat = MagicMock()
        mock_model_instance = mock_generative_model.return_value
        mock_model_instance.start_chat.return_value = mock_chat

        # Define the sequence of responses from the model
        response_1 = MagicMock()
        response_1.text = """
Thought: I need to find the video ID for 'Frozen'.
Action: database_tool
Action Input: Frozen
"""

        response_2 = MagicMock()
        response_2.text = """
Thought: I have the video ID 'vid_67890'. Now I need to analyze it.
Action: video_analysis_tool
Action Input: vid_67890
"""

        response_3 = MagicMock()
        response_3.text = """
Thought: The analysis shows no violence.
Final Answer: {"is_violent": false, "age_rating": "PG", "reasoning": "No violence detected."}
"""

        mock_chat.send_message.side_effect = [response_1, response_2, response_3]

        agent = FilmClassificationAgent()
        query = "Rate the movie 'Frozen'"
        result = agent.run(query)

        result_json = json.loads(result)
        self.assertFalse(result_json["is_violent"])
        self.assertEqual(result_json["age_rating"], "PG")

if __name__ == "__main__":
    unittest.main()

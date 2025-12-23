import json
import re
from typing import Dict, Any, List, Optional
import vertexai
from vertexai.generative_models import GenerativeModel, ChatSession, GenerationConfig
from tools import database_tool, video_analysis_tool

class FilmClassificationAgent:
    def __init__(self, project_id: str = "mock-project", location: str = "us-central1"):
        # Initialize Vertex AI (this might fail without credentials in real env, but we are mocking in tests)
        # We wrap it in try-except to allow instantiation in environments without creds if we are just testing logic
        try:
            vertexai.init(project=project_id, location=location)
            self.model = GenerativeModel("gemini-3-flash-preview")
        except Exception as e:
            print(f"Warning: Failed to initialize Vertex AI: {e}")
            self.model = None

    def _get_system_prompt(self) -> str:
        return """
You are a film classification agent. Your job is to classify movies based on their content, specifically looking for violence.

You have access to the following tools:

database_tool: Look up a movie by title to get its ID and metadata. Input is a string (title).
video_analysis_tool: Analyze the video content using its ID. Input is a string (video_id).

Use the following format to answer the user request:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [database_tool, video_analysis_tool]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Classification Rules:
- If `violence_indicators` contains items like "punching", "gunfire", "fighting", "killing", set `is_violent` to true.
- If `blood_severity` is "high" or "medium", set `is_violent` to true.
- If `blood_severity` is "high" or there is graphic violence/gore, the Age Rating is "R".
- If there is nudity, the Age Rating is "R".
- If `violence_indicators` are present but blood is "none" or "low", it might be "PG13" or "NC16".
- If there is no violence, it might be "PG".

Final Answer Format:
The Final Answer must be a JSON object with the following keys:
{
    "is_violent": boolean,
    "age_rating": string (one of "R", "PG13", "NC16", "PG", "G"),
    "reasoning": string (explanation of the rating)
}
Example:
Final Answer: {"is_violent": true, "age_rating": "R", "reasoning": "Contains high blood severity and intense fighting."}
"""

    def run(self, query: str) -> str:
        if not self.model:
            return "Error: Model not initialized."

        return self._execute_loop(query)

    def _execute_loop(self, query: str) -> str:
        chat = self.model.start_chat()

        # Initial message: System Prompt + Query
        # We send this as the first user message.
        current_input = self._get_system_prompt() + f"\nQuestion: {query}\n"

        max_steps = 10

        # Configure generation to stop at "Observation:" to prevent hallucinations
        generation_config = GenerationConfig(stop_sequences=["Observation:"])

        for _ in range(max_steps):
            response = chat.send_message(current_input, generation_config=generation_config)
            response_text = response.text

            # Check for Final Answer
            final_answer_match = re.search(r"Final Answer:\s*(.+)", response_text, re.DOTALL)
            if final_answer_match:
                return final_answer_match.group(1).strip()

            # Check for Action
            action_match = re.search(r"Action:\s*(.+)", response_text)
            action_input_match = re.search(r"Action Input:\s*(.+)", response_text)

            if action_match and action_input_match:
                action = action_match.group(1).strip()
                action_input = action_input_match.group(1).strip()

                # Strip quotes from action input if present (common LLM artifact)
                action_input = action_input.strip('"').strip("'")

                if action == "database_tool":
                    observation = database_tool(action_input)
                elif action == "video_analysis_tool":
                    observation = video_analysis_tool(action_input)
                else:
                    observation = f"Error: Unknown tool '{action}'"

                # The next input to the model is just the observation
                current_input = f"Observation: {observation}\n"
            else:
                # If the model didn't produce an action, we can't proceed in a ReAct loop.
                # It might have hallucinated or got stuck.
                # We'll try to nudge it.
                if "Thought:" in response_text:
                     current_input = "Please continue. If you have the answer, state 'Final Answer:'."
                else:
                     # Unexpected state
                     current_input = "Please provide a Thought and Action, or a Final Answer."

        return "Error: Maximum steps reached."

from agent import FilmClassificationAgent
import os

def main():
    print("Initializing Film Classification Agent...")
    # You can set project_id here if needed, or rely on defaults/gcloud config
    agent = FilmClassificationAgent(project_id="your-project-id")

    query = "Rate the movie 'The Matrix'"
    print(f"Processing query: {query}")

    try:
        result = agent.run(query)
        print("\nResult:")
        print(result)
    except Exception as e:
        print(f"\nAn error occurred: {e}")

if __name__ == "__main__":
    main()

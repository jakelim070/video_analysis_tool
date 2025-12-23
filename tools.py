import json

def database_tool(title: str) -> str:
    """
    Look up a movie in the database to find its ID and metadata.

    Args:
        title: The title of the movie.

    Returns:
        JSON string containing video_id, title, and year.
    """
    # Mock database
    db = {
        "the matrix": {"video_id": "vid_12345", "title": "The Matrix", "year": 1999},
        "frozen": {"video_id": "vid_67890", "title": "Frozen", "year": 2013}
    }

    key = title.lower().strip()
    if key in db:
        return json.dumps(db[key])
    else:
        return json.dumps({"error": "Movie not found"})

def video_analysis_tool(video_id: str) -> str:
    """
    Analyze the video content for violence and other content indicators.

    Args:
        video_id: The ID of the video to analyze.

    Returns:
        JSON string containing violence_indicators, blood_severity, and description.
    """
    # Mock analysis results
    analysis_db = {
        "vid_12345": {
            "violence_indicators": ["punching", "gunfire", "martial arts"],
            "blood_severity": "high",
            "description": "Scene contains intense fighting sequences with visible blood and gun violence."
        },
        "vid_67890": {
            "violence_indicators": [],
            "blood_severity": "none",
            "description": "Animated movie with some mild peril but no graphic violence."
        }
    }

    if video_id in analysis_db:
        return json.dumps(analysis_db[video_id])
    else:
        return json.dumps({"error": "Video analysis not found"})

"""Emotion detection using the Watson NLP library."""
import requests

URL = (
    "https://sn-watson-emotion.labs.skills.network/v1/"
    "watson.runtime.nlp.v1/NlpService/EmotionPredict"
)
HEADERS = {"grpc-metadata-mm-model-id": "emotion_aggregated-workflow_lang_en_stock"}
EMOTIONS = ["anger", "disgust", "fear", "joy", "sadness"]


def emotion_detector(text_to_analyze):
    """Analyze the emotions in the given text.

    Returns a dictionary with the score for anger, disgust, fear, joy and sadness,
    plus the dominant emotion. If the service rejects the input (status code 400,
    for example a blank statement), every value in the dictionary is None.
    """
    payload = {"raw_document": {"text": text_to_analyze}}
    response = requests.post(URL, json=payload, headers=HEADERS, timeout=10)

    # Blank or invalid input: return None for every value
    if response.status_code == 400:
        result = {emotion: None for emotion in EMOTIONS}
        result["dominant_emotion"] = None
        return result

    # Extract the emotion scores from the response
    scores = response.json()["emotionPredictions"][0]["emotion"]
    result = {emotion: scores[emotion] for emotion in EMOTIONS}

    # Find the emotion with the highest score
    result["dominant_emotion"] = max(EMOTIONS, key=lambda emotion: result[emotion])
    return result

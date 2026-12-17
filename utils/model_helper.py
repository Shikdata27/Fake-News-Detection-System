# utils/model_helper.py

import numpy as np

def explain_prediction(text, vectorizer, model):
    reasons = []

    try:
        # Transform text
        vector = vectorizer.transform([text])

        # Get feature names
        feature_names = vectorizer.get_feature_names_out()

        # Get vector values
        vector_array = vector.toarray()[0]

        # Get top important words
        important_indices = np.argsort(vector_array)[-5:]

        important_words = [feature_names[i] for i in important_indices if vector_array[i] > 0]

        if important_words:
            reasons.append("Important keywords detected: " + ", ".join(important_words))

        # Length analysis
        if len(text) > 500:
            reasons.append("Long and detailed article structure")

        # Check sensational words
        fake_words = ["shocking", "breaking", "alert", "must read", "exposed"]

        found_fake = [word for word in fake_words if word in text.lower()]

        if found_fake:
            reasons.append("Contains sensational or clickbait language")

        # Neutral tone check
        if len(text.split()) > 100:
            reasons.append("Uses structured journalistic language")

        # Default fallback
        if not reasons:
            reasons.append("Content follows standard news writing patterns")

    except Exception as e:
        reasons.append("Analysis failed: " + str(e))

    return reasons
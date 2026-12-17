def explain_prediction(text, prediction, confidence):

    def explain_prediction(text, prediction, confidence):

        reasons = []

        # Length check
        if len(text) < 200:
            reasons.append("Short content — less reliable")

        # Sensational words
        sensational_words = [
            "shocking",
            "breaking",
            "unbelievable",
            "must read",
            "exposed",
            "truth revealed"
        ]

        for word in sensational_words:
            if word.lower() in text.lower():
                reasons.append(f"Sensational word detected: '{word}'")

        # Confidence check
        if confidence < 60:
            reasons.append("Low model confidence")

        if prediction == 0:
            reasons.append("Fake news pattern similarity detected")
        else:
            reasons.append("Content matches real news patterns")

        if len(reasons) == 0:
            reasons.append("No major risk signals detected")

        return reasons
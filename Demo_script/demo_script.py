import pickle

# Load saved pipeline model
with open("/content/sentiment_Logistic_Regression_pipeline.pkl", "rb") as f:
    model = pickle.load(f)

# Demo loop
while True:
    text = input("Enter a review (or type 'exit' to quit): ")
    if text.lower() == "exit":
        print("Exiting demo...")
        break

    prediction = model.predict([text])[0]
    sentiment = "Positive" if prediction == 1 else "Negative"
    print(f"Predicted Sentiment: {sentiment}\n")

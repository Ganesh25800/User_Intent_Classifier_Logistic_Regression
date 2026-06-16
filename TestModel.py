import joblib

model = joblib.load('models/First_Stage_User_Intent_Classifier_Model.pkl')
vectorizer = joblib.load('models/First_Stage_User_Intent_Vectorizer.pkl')

def getResponse(user_input):
    message_vector = vectorizer.transform([user_input])

    predicted = model.predict(message_vector)[0]

    return "Command" if predicted == 1 else "Question"

while True:

    user = input("Input: ")

    print(f"\nYou Asked a : {getResponse(user)}\n")

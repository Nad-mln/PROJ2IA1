
import warnings
warnings.filterwarnings('ignore')

import streamlit as st
import pandas as pd
import requests
import pickle

from user import user_input

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# =========================
# CONFIG
# =========================
url = "http://127.0.0.1:5000/model"


# =========================
# MAIN
# =========================
def main():

    st.title("Prédiction du niveau de qualité de l’air")

    menu = st.sidebar.selectbox(
        "Navigation",
        ["Accueil", "Apprentissage et comparaison", "Prédiction"]
    )

    # =========================
    # ACCUEIL
    # =========================
    if menu == "Accueil":
        st.write("Application de prédiction de la qualité de l’air")

    # =========================
    # APPRENTISSAGE
    # =========================
    elif menu == "Apprentissage et comparaison":

        st.subheader("Apprentissage des modèles")

        data = pd.read_csv("../pollution.csv")
        data = data.dropna()

        DataML = data.values
        X = DataML[:, :-1]
        Y = DataML[:, -1]

        Test = 0.3
        x_train, x_test, y_train, y_test = train_test_split(
            X, Y, test_size=Test
        )

        choix = st.multiselect(
            "Choisir les modèles",
            ["Decision Tree", "Random Forest", "KNN",
             "Logistic Regression", "Naive Bayes", "SVM"]
        )

        if st.button("Lancer l'apprentissage"):

            results = []

            for algo in choix:

                if algo == "Decision Tree":
                    model = DecisionTreeClassifier()
                    filename = "Decision_Tree.pkl"

                elif algo == "Random Forest":
                    model = RandomForestClassifier()
                    filename = "Random_Forest.pkl"

                elif algo == "KNN":
                    model = KNeighborsClassifier()
                    filename = "KNN.pkl"

                elif algo == "Logistic Regression":
                    model = LogisticRegression(max_iter=1000)
                    filename = "Logistic_Regression.pkl"

                elif algo == "Naive Bayes":
                    model = GaussianNB()
                    filename = "Naive_Bayes.pkl"

                elif algo == "SVM":
                    model = SVC(probability=True)
                    filename = "SVM.pkl"

                model.fit(x_train, y_train)
                y_pred = model.predict(x_test)
                acc = accuracy_score(y_test, y_pred)
                prec = precision_score(y_test, y_pred, average='weighted')
                rec = recall_score(y_test, y_pred, average='weighted')
                f1 = f1_score(y_test, y_pred, average='weighted')

                results.append({
                    "Modèle": algo,
                    "Accuracy": round(acc, 3),
                    "Precision": round(prec, 3),
                    "Recall": round(rec, 3),
                    "F1-score": round(f1, 3)
                })

                # sauvegarde
                pickle.dump(model, open(f"../serveur/models/{filename}", "wb"))

            df = pd.DataFrame(results)

            st.write("### Résultats")
            st.dataframe(df)
            st.bar_chart(df.set_index("Modèle"))

            st.success("Modèles sauvegardés")

    elif menu == "Prédiction":

        st.sidebar.header('Entrer les mesures : ')   
        analyse = user_input()
        st.write(analyse)

        models = ["Decision_Tree.pkl", "Random_Forest.pkl", "KNN.pkl"]
        model_choice = st.selectbox("Choisir le modèle", models)

        if st.button("Prédire"):

            data_to_send = analyse.copy()
            data_to_send["model"] = model_choice

            rep = requests.post(url, json=data_to_send)
            dict_reponse = rep.json()
            pred = dict_reponse['class']
            prob = dict_reponse['proba']

            labels = ["Bonne", "Modérée", "Mauvaise", "Dangereuse"]

            st.write(f"## Qualité : {labels[pred]}")
            st.write(f"## Probabilité : {round(prob*100,2)} %")


# =========================
# RUN
# =========================
if __name__ == '__main__':
    main()
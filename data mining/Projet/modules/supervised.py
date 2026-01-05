from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
import pandas as pd
from modules.evaluation import evaluate_classification, evaluate_regression

def train_supervised_model(df, task, target, features, test_size, algo, params):
    if not features:
        return "Please select at least one feature.", None

    X = pd.get_dummies(df[features])
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    
    if task == "Classification":
        if algo == "KNN":
            model = KNeighborsClassifier(n_neighbors=int(params.get('k', 5)))
        elif algo == "SVM":
            model = SVC(C=float(params.get('c', 1.0)))
        elif algo == "Decision Tree":
            model = DecisionTreeClassifier(max_depth=int(params.get('depth', 10)))
        elif algo == "Random Forest":
            model = RandomForestClassifier(n_estimators=int(params.get('n_estimators', 100)))
            
    else: # Regression
        if algo == "Linear Regression":
            model = LinearRegression()
        elif algo == "SVR":
            model = SVR(C=float(params.get('c', 1.0)))
            
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    if task == "Classification":
        return evaluate_classification(y_test, y_pred)
    else:
        return evaluate_regression(y_test, y_pred)

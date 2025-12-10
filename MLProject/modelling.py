import pandas as pd
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def train_model():
    # Load Data
    data = pd.read_csv('insurance_clean.csv')

    # Pisahkan Fitur (X) dan Target (y)
    X = data.drop('charges', axis=1)
    y = data['charges']

    # Split Train/Test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # etup MLflow
    mlflow.set_experiment("Eksperimen Daviq")

    with mlflow.start_run():
        print("Memulai training...")
        
        # Hyperparameters
        n_estimators = 100
        max_depth = 10
        random_state = 42

        # Training Model 
        model = RandomForestRegressor(
            n_estimators=n_estimators, 
            max_depth=max_depth, 
            random_state=random_state
        )
        model.fit(X_train, y_train)

        # Evaluasi 
        predictions = model.predict(X_test)
        mse = mean_squared_error(y_test, predictions)
        rmse = mse ** 0.5
        mae = mean_absolute_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)

        print(f"Training Selesai. RMSE: {rmse:.2f}, R2: {r2:.2f}")

        # LOGGING MANEUAL
        
        # Log Hyperparameters
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("random_state", random_state)

        # Log Metrics
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2_score", r2)

        # Log Model (Menyimpan model)
        mlflow.sklearn.log_model(model, "model_random_forest")

        # Log Artifact (Gambar Plot)
        # Membuat scatter plot Actual vs Predicted
        plt.figure(figsize=(8, 6))
        plt.scatter(y_test, predictions, alpha=0.5)
        plt.xlabel("Actual Charges")
        plt.ylabel("Predicted Charges")
        plt.title("Actual vs Predicted Insurance Charges")
        plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2) # Garis diagonal
        
        plot_filename = "actual_vs_predicted.png"
        plt.savefig(plot_filename)
        
        # Upload gambar ke MLflow
        mlflow.log_artifact(plot_filename)
        
        print("Logging ke MLflow berhasil")

if __name__ == "__main__":
    train_model()
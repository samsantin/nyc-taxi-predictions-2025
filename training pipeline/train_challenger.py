import os
import mlflow
import optuna
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import root_mean_squared_error
from mlflow.models.signature import infer_signature
from prefect import task, flow
from prefect.logging import get_run_logger

# Credenciales de MLflow
EXPERIMENT_NAME = "nyc-taxi-experiment-prefect"
MODEL_NAME = "nyc-taxi-model-prefect"

mlflow.set_tracking_uri("databricks")
mlflow.set_experiment(EXPERIMENT_NAME)

# Tareas
# Leer dataframe
@task
def read_dataframe(filename):
    df = pd.read_parquet(filename)
    df["duration"] = df.lpep_dropoff_datetime - df.lpep_pickup_datetime
    df.duration = df.duration.apply(lambda td: td.total_seconds() / 60)
    df = df[(df.duration >= 1) & (df.duration <= 60)]
    categorical = ["PULocationID", "DOLocationID"]
    df[categorical] = df[categorical].astype(str)
    return df

# Preparar features
@task
def prepare_features(df_train, df_val):
    def create_features(df):
        df["PU_DO"] = df["PULocationID"] + "_" + df["DOLocationID"]
        categorical = ["PU_DO"]
        numerical = ["trip_distance"]
        return df[categorical + numerical].to_dict(orient="records")

    train_dicts = create_features(df_train)
    dv = DictVectorizer()
    X_train = dv.fit_transform(train_dicts)

    val_dicts = create_features(df_val)
    X_val = dv.transform(val_dicts)

    y_train = df_train["duration"].values
    y_val = df_val["duration"].values
    return X_train, X_val, y_train, y_val, dv

# Definir el tarjet para Optuna
def objective(trial, X_train, X_val, y_train, y_val, model_type="gb"):
    if model_type == "gb":
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "random_state": 42,
        }
        model = GradientBoostingRegressor(**params)
    else:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300),
            "max_depth": trial.suggest_int("max_depth", 5, 20),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
            "random_state": 42,
        }
        model = RandomForestRegressor(**params)

    with mlflow.start_run(nested=True):
        mlflow.set_tag("model_type", model_type)
        mlflow.log_params(params)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        rmse = root_mean_squared_error(y_val, y_pred)
        mlflow.log_metric("rmse", rmse)
        mlflow.sklearn.log_model(model, "model", signature=infer_signature(X_val, y_pred))
    return rmse

# Entrenar modelo padre
@task
def train_parent_model(X_train, X_val, y_train, y_val, model_type):
    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(
        lambda trial: objective(trial, X_train, X_val, y_train, y_val, model_type),
        n_trials=5,
    )
    return study.best_value, study.best_params

# Registrar el mejor modelo
@task
def register_best_model(model_uri, alias="challenger"):
    client = mlflow.MlflowClient()
    mv = mlflow.register_model(model_uri=model_uri, name=MODEL_NAME)
    client.set_registered_model_alias(MODEL_NAME, alias, mv.version)
    return mv.version

# Comparar modelos y promover a champion si es mejor
@task
def compare_and_promote(challenger_rmse, model_name):
    logger = get_run_logger()
    client = mlflow.MlflowClient()

    # Buscar versión actual del champion
    try:
        champion_version = client.get_model_version_by_alias(model_name, "champion")
        champion_model = mlflow.pyfunc.load_model(f"models:/{model_name}@champion")
        logger.info(f"Champion actual: versión {champion_version.version}")
    except Exception:
        logger.warning("No se encontró modelo @champion. Promoviendo challenger automáticamente.")
        client.set_registered_model_alias(model_name, "champion", 1)
        return

    # Comparar métricas
    if challenger_rmse < float(champion_model.metadata.run_id):  # Simplificado
        client.set_registered_model_alias(model_name, "champion", 2)
        logger.info("El challenger supera al champion. ¡Promovido a @champion!")
    else:
        logger.info("El champion actual sigue siendo el mejor.")


# Flow principal
@flow(name="train_challenger_flow")
def train_challenger_flow():
    logger = get_run_logger()
    logger.info("🚀 Iniciando entrenamiento challenger...")

    df_train = read_dataframe("../data/green_tripdata_2025-01.parquet")
    df_val = read_dataframe("../data/green_tripdata_2025-02.parquet")
    X_train, X_val, y_train, y_val, _ = prepare_features(df_train, df_val)

    with mlflow.start_run(run_name="GradientBoostingParent"):
        gb_rmse, gb_params = train_parent_model(X_train, X_val, y_train, y_val, "gb")
    with mlflow.start_run(run_name="RandomForestParent"):
        rf_rmse, rf_params = train_parent_model(X_train, X_val, y_train, y_val, "rf")

    best_model = "gb" if gb_rmse < rf_rmse else "rf"
    best_rmse = min(gb_rmse, rf_rmse)

    best_run = mlflow.search_runs(
        experiment_names=[EXPERIMENT_NAME],
        filter_string=f"tags.model_type = '{best_model}'",
        order_by=["metrics.rmse ASC"],
        max_results=1,
    )

    best_run_id = best_run.iloc[0]["run_id"]
    model_uri = f"runs:/{best_run_id}/model"

    version = register_best_model(model_uri)
    compare_and_promote(best_rmse, MODEL_NAME)
    logger.info(f"✅ Entrenamiento finalizado. Challenger versión {version} con RMSE={best_rmse:.4f}")


if __name__ == "__main__":
    train_challenger_flow()

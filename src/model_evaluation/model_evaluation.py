
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def evaluate_model(model, X_train, X_test, y_train, y_test):

    # Generate predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # Training metrics
    train_mae = mean_absolute_error(y_train, y_train_pred)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    train_r2 = r2_score(y_train, y_train_pred)

    # Testing metrics
    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    test_r2 = r2_score(y_test, y_test_pred)

    # Display evaluation results
    results = pd.DataFrame({
        "Dataset": ["Train", "Test"],
        "MAE": [train_mae, test_mae],
        "RMSE": [train_rmse, test_rmse],
        "R2 Score": [train_r2, test_r2]
    })

    print("\nModel Evaluation Results:")
    print(results.to_string(index=False))

    return results

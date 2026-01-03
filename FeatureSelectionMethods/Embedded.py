import pandas as pd
from sklearn.ensemble import RandomForestClassifier

def feature_selection_rf(X_train, y_train, X_test, work_directory, top_n_feature=15):
    rf_model = RandomForestClassifier(n_estimators=1000, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)

    feature_importances = rf_model.feature_importances_

    # 3. SIRALAMA VE SEÇME
    # Skorları özellik isimleriyle eşleştirip bir Seriye çeviriyoruz
    feature_importances_series = pd.Series(feature_importances, index=X_train.columns)

    # En yüksek skora sahip top_k özelliği seç
    top_selected_n_features = feature_importances_series.sort_values(ascending=False).head(top_n_feature).index.to_list()

    print(f"\nEmbedded Method RF, Seçilen En İyi {top_n_feature} Özellik")
    print(top_selected_n_features)

    # Pipeline devamı için:
    result_X_train = X_train[top_selected_n_features]
    result_X_test = X_test[top_selected_n_features]

    result_X_train.to_csv(work_directory + "/Datasets/EmbeddedMethodXTrainData.csv")
    result_X_test.to_csv(work_directory + "/Datasets/EmbeddedMethodXTestData.csv")

    return result_X_train, result_X_test
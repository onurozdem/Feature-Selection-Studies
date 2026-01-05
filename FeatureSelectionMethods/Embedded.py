import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel

def feature_selection_rf(X_train, y_train, X_test, work_directory, top_n_feature=15):
    """
    Embedded yöntem için random forest yöntemi kullanarak özellik önemi metrikleri aracılığı ile özellik seçimi yapan fonksiyon
    :param X_train: EĞitim verisi
    :param y_train: eğitim hedef verisi
    :param X_test: test verisi
    :param work_directory: projenin çalıştığı dizin
    :param top_n_feature: kaç özellik çıktı elde edilmek isteniyor
    :return: kolonları elenmiş eğitim ve test veri setelri döner
    """
    rf_model = RandomForestClassifier(n_estimators=1000, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)

    # özelliklerin önem derecelerini elde etme
    feature_importances = rf_model.feature_importances_

    # sıral ve belirtilen sayıda özelllik elde et
    feature_importances_series = pd.Series(feature_importances, index=X_train.columns)
    top_selected_n_features = feature_importances_series.sort_values(ascending=False).head(top_n_feature).index.to_list()

    print(f"\nEmbedded Method RF, Seçilen En İyi {top_n_feature} Özellik")
    print(top_selected_n_features)

    # veri setlerini atar ve kaydeder
    result_X_train = X_train[top_selected_n_features]
    result_X_test = X_test[top_selected_n_features]

    result_X_train.to_csv(work_directory + "/Datasets/EmbeddedMethodXTrainData.csv")
    result_X_test.to_csv(work_directory + "/Datasets/EmbeddedMethodXTestData.csv")

    return result_X_train, result_X_test, top_selected_n_features


def feature_selection_rf_automatic(X_train, y_train, X_test, work_directory, threshold='mean'):
    """
    Random Forest kullanarak özellikleri önem derecesine göre otomatik seçer.
    Sabit bir sayı yerine, belirlenen eşik değerini (varsayılan: ortalama önem) geçenleri alır.
    :param X_train: EĞitim verisi
    :param y_train: eğitim hedef verisi
    :param X_test: test verisi
    :param work_directory: projenin çalıştığı dizin
    :param threshold her adımda dinamik olarak x method göre belirlenen eşik değeri ile durumunun incelenmesini sağlayan
    :return kolonları elenmiş eğitim ve test veri setelri döner
    """

    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)

    # seçim mekanizmasının uygulanması
    selector = SelectFromModel(rf_model, threshold=threshold, prefit=True)

    # seçilen özelliklerin alınması
    selected_feature_indices = selector.get_support(indices=True)
    top_selected_features = X_train.columns[selected_feature_indices].tolist()
    all_importances = rf_model.feature_importances_
    selected_importances = all_importances[selected_feature_indices]

    # önem derecesine göre sıralama
    df_scores = pd.DataFrame({
        'feature': top_selected_features,
        'importance': selected_importances
    }).sort_values(by='importance', ascending=False)
    top_selected_features_sorted = df_scores['feature'].tolist()

    print(f"\nDinamik embedded Method, Seçilen En İyi {len(top_selected_features)} Özellik:")
    print(top_selected_features_sorted)


    # veri setlerini atar ve kaydeder
    result_X_train = X_train[top_selected_features_sorted]
    result_X_test = X_test[top_selected_features_sorted]

    result_X_train.to_csv(f"{work_directory}/Datasets/EmbeddedMethodAuto_XTrain.csv", index=False)
    result_X_test.to_csv(f"{work_directory}/Datasets/EmbeddedMethodAuto_XTest.csv", index=False)

    return result_X_train, result_X_test, top_selected_features_sorted
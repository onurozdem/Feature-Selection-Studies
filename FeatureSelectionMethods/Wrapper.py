from sklearn.datasets import make_friedman1
from sklearn.feature_selection import RFE, RFECV
from sklearn.model_selection import KFold
from sklearn.svm import SVR
from sklearn.linear_model import LogisticRegression

def feature_selection_rfe(X_train, y_train, X_test, work_directory, top_n_feature=15):
    """
    Recursive Feature Elimination(RFE) yöntemini Lojistik Regresyon algoritması ile birlikte kullanarak en iyi n özelliği belirleyen fonksiyonudr
    :param X_train: EĞitim verisi
    :param y_train: eğitim hedef verisi
    :param X_test: test verisi
    :param work_directory: projenin çalıştığı dizin
    :param top_n_feature: kaç özellik çıktı elde edilmek isteniyor
    :return: kolonları elenmiş eğitim ve test veri setelri döner
    """

    logreg = LogisticRegression(solver='liblinear', max_iter=1000, random_state=42)
    # her adımda 1 özellik atar
    rfe_selector = RFE(estimator=logreg, n_features_to_select=top_n_feature, step=1)

    print("RFE işlemi çalışıyor, en zayıf özellikler eleniyor...")
    rfe_selector.fit(X_train, y_train)

    # seçilen özeliklerin ayıklanması
    selected_mask = rfe_selector.support_
    top_selected_n_features = X_train.columns[selected_mask]

    print(f"\nWrapper Method RFE, Seçilen En İyi {top_n_feature} Özellik:")
    print(top_selected_n_features.tolist())

    # veri setlerini atar ve kaydeder
    result_X_train = X_train[top_selected_n_features]
    result_X_test = X_test[top_selected_n_features]

    result_X_train.to_csv(work_directory + "/Datasets/WrapperMethodXTrainData.csv")
    result_X_test.to_csv(work_directory + "/Datasets/WrapperMethodXTestData.csv")

    return result_X_train, result_X_test, top_selected_n_features


def feature_selection_rfecv(X_train, y_train, X_test, work_directory):
    """5 katmanlı validasyon yaparak her adımda bir tane feature eler
    :param X_train: EĞitim verisi
    :param y_train: eğitim hedef verisi
    :param X_test: test verisi
    :param work_directory: projenin çalıştığı dizin
    :return kolonları elenmiş eğitim ve test veri setelri döner"""
    model = LogisticRegression(solver='liblinear', random_state=42)
    rfecv = RFECV(
        estimator=model,
        step=1,
        cv=KFold(5),
        min_features_to_select=1,
        n_jobs=-1,
        verbose=True
    )

    rfecv.fit(X_train, y_train)

    # Sonuçları Çekme
    optimal_feature_count = rfecv.n_features_
    best_features = X_train.columns[rfecv.support_].tolist()

    print(f"Optimum Özellik Sayısı: {optimal_feature_count}")

    # veri setlerini atar ve kaydeder
    result_X_train = X_train[best_features]
    result_X_test = X_test[best_features]

    result_X_train.to_csv(work_directory + "/Datasets/WrapperMethodXTrainData.csv")
    result_X_test.to_csv(work_directory + "/Datasets/WrapperMethodXTestData.csv")

    return result_X_train, result_X_test, best_features
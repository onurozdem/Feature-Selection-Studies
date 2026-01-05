import time
from sklearn.model_selection import KFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


def cross_validation(model_name, X_train, y_train, scoring, cv=5, l1_ratio=0, c=1.0):
    """
    Lojistik regresyon için eğitim anında n-fol cross validation yöntemi ile eğitimin performansının izlenmesini sağlayan fonksiyondur
    :param model_name:
    :param X_train: EĞitim verisi
    :param y_train: eğitim hedef verisi
    :param scoring: ölçülmesi istenen sonuç metrik listesi
    :param cv: n katmanda çapraz kontrol yapılacak
    :param l1_ratio: L1/L2 arasındaki dengeyi sağlayan katsayı
    :param c: değişkenlerin ağırlıklarını etkileyecek katsayı
    """
    # Model ve CV yapısı
    pipeline = make_pipeline(StandardScaler(), LogisticRegression(solver='liblinear', l1_ratio=l1_ratio, C=c))
    kf = KFold(n_splits=cv, shuffle=True, random_state=42)

    cv_results = cross_validate(pipeline, X_train, y_train, cv=kf, scoring=scoring)

    # CV Sonuçlarını Raporlama
    print(f"\n{model_name} Ortalama CV Doğruluk (Accuracy): {cv_results['test_accuracy'].mean():.4f}")
    print(f"{model_name} Ortalama CV F1 Skoru           : {cv_results['test_f1'].mean():.4f}")
    print(f"{model_name} Eğitim süresi                  : {cv_results['fit_time'].sum():.4f}")
    print("-" * 50)

def train_test_model(model_name, X_train, y_train, X_test, y_test, scoring, cv=5, l1_ratio=0, c=1.0):
    """
    Lojistik regresyon için eğitim ve test işlemlerini gerçekleştiren fonksiyondur
    :param model_name:
    :param X_train: EĞitim verisi
    :param y_train: eğitim hedef verisi
    :param X_train: Test verisi
    :param y_train: test hedef verisi
    :param scoring: ölçülmesi istenen sonuç metrik listesi
    :param cv: n katmanda çapraz kontrol yapılacak
    :param l1_ratio: L1/L2 arasındaki dengeyi sağlayan katsayı
    :param c: değişkenlerin ağırlıklarını etkileyecek katsayı
    :return: modelin test kümesi üzerindeki performansını ölçen metrikleri döner
    """
    # lojistik regresyonda ölçkeleme önemli pipeline yapısında modellere dahil edildi ölçekleme
    pipeline = make_pipeline(StandardScaler(), LogisticRegression(solver='liblinear', l1_ratio=l1_ratio, C=c, random_state=42))
    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    end = time.perf_counter()

    print(f"{model_name} Eğitim Süresi     : {end - start:.4f} saniye")

    y_pred = pipeline.predict(X_test)

    # accuracy hesabı
    accuracy = accuracy_score(y_test, y_pred)
    print(f"{model_name} Accuracy Score    : {accuracy:.4f}")

    # f1 hesabı
    f1 = f1_score(y_test, y_pred)
    print(f"{model_name} F1 Score (Binary)  : {f1:.4f}")

    confusion_matrix_result = confusion_matrix(y_test, y_pred)

    harmonic_mean_score = (2 * accuracy * f1) / (accuracy + f1)

    return harmonic_mean_score, accuracy, f1, confusion_matrix_result, (end - start)
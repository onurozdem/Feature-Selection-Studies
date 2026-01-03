from sklearn.datasets import make_friedman1
from sklearn.feature_selection import RFE
from sklearn.svm import SVR
from sklearn.linear_model import LogisticRegression

def feature_selection_rfe(X_train, y_train, X_test, work_directory, top_n_feature=15):
    logreg = LogisticRegression(solver='liblinear', max_iter=1000, random_state=42)
    # her adımda 1 özellik atar
    rfe_selector = RFE(estimator=logreg, n_features_to_select=top_n_feature, step=1)

    print("RFE işlemi çalışıyor, en zayıf özellikler eleniyor...")
    rfe_selector.fit(X_train, y_train)

    # 4. SEÇİLEN ÖZELLİKLERİ ALMA
    # rfe.support_ bize True/False maskesi döner
    selected_mask = rfe_selector.support_
    top_selected_n_features = X_train.columns[selected_mask]

    print(f"\nWrapper Method RFE, Seçilen En İyi {top_n_feature} Özellik:")
    print(top_selected_n_features.tolist())

    # --- SONRAKİ ADIM İÇİN HAZIRLIK ---
    # Model eğitimi için sadece bu kolonları kullanın:
    result_X_train = X_train[top_selected_n_features]
    result_X_test = X_test[top_selected_n_features]

    result_X_train.to_csv(work_directory + "/Datasets/WrapperMethodXTrainData.csv")
    result_X_test.to_csv(work_directory + "/Datasets/WrapperMethodXTestData.csv")

    return result_X_train, result_X_test
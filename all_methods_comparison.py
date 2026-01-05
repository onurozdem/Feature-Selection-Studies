import pandas as pd
from FeatureSelectionMethods import Embedded, Filter, Wrapper
from Models import LogisticRegression as lr
from Utils import DataReader as dr
from Utils import ConfigHandler as ch
from Evaluation import ConfusionMatrix as cm



if __name__ == "__main__":
    methods = ["all_feature_model", "filter_feature_model", "wrapper_feature_model", "embedded_feature_model"]
    # ayarları okur
    configs = ch.ConfigParser().read_config()
    #veri setlerini kayıtlı oldukları dizinden okur
    X_train, y_train, X_test, y_test = dr.read_train_test_data(configs["project"]["work_directory"])

    # tüm değişkenler ile yapılacak eğitim ve test için farklı dğeişkene atama yapılır
    all_feature_model_X_train = X_train
    all_feature_model_X_test = X_test

    # filter yöntemine göre özellikseçimi yapılır
    filter_feature_model_X_train, filter_feature_model_X_test, top_selected_n_filter_features = Filter.feature_selection_pearson(X_train=X_train,
                                                          y_train=y_train,
                                                          X_test=X_test,
                                                          work_directory=configs["project"]["work_directory"],
                                                          correlation_method=configs["model"]["correlation_method"],
                                                          threshold=configs["model"]["correlation_threshold"],
                                                          top_n_feature=configs["model"]["top_n_feature"])

    # wrapper yöntemine göre özellikseçimi yapılır
    wrapper_feature_model_X_train, wrapper_feature_model_X_test, top_selected_n_wrapper_features = Wrapper.feature_selection_rfe(X_train=X_train,
                                                                              X_test=X_test,
                                                                              y_train=y_train,
                                                                              work_directory=configs["project"]["work_directory"],
                                                                              top_n_feature=configs["model"]["top_n_feature"])

    # embedded yöntemine göre özellikseçimi yapılır
    embedded_feature_model_X_train, embedded_feature_model_X_test, top_selected_n_embedded_features = Embedded.feature_selection_rf(X_train=X_train,
                                                                                X_test=X_test,
                                                                                y_train=y_train,
                                                                                work_directory=configs["project"]["work_directory"],
                                                                                top_n_feature=configs["model"]["top_n_feature"])

    all_result = []
    selected_features = []
    all_features = []
    best_model = {"model": "", "score": 0, "confusion_matrix": ""}
    # tüm yöntemler döngü şeklinde çalıştırılır
    for method in methods:
        #validayon adımında gözlem yapılır
        lr.cross_validation(model_name=f"{method}",
                            X_train=globals().get(f"{method}_X_train"),
                            y_train=y_train,
                            scoring=configs["model"]["scoring_metrics"],
                            cv=configs["model"]["k_fold_validation"],
                            l1_ratio=configs["model"][f"{method}_parameters"][0]["l1_ratio"],
                            c=configs["model"][f"{method}_parameters"][0]["c"])

        # model eğitimi gerçekleştirilir ve testi gerçekleştirilir
        model_score, accuracy, f1, confusion_matrix_result, train_time = lr.train_test_model(model_name=f"{method}",
                                          X_train=globals().get(f"{method}_X_train"),
                                          y_train=y_train,
                                          X_test=globals().get(f"{method}_X_test"),
                                          y_test=y_test,
                                          scoring=configs["model"]["scoring_metrics"],
                                          cv=configs["model"]["k_fold_validation"],
                                          l1_ratio=configs["model"][f"{method}_parameters"][0]["l1_ratio"],
                                          c=configs["model"][f"{method}_parameters"][0]["c"])

        all_result.append({"model":method, "feature_number": len(globals().get(f"{method}_X_train").columns), "score":model_score, "accuracy":accuracy, "f1":f1, "train_time":train_time})
        selected_features.append({"model": method, "columns": globals().get(f"{method}_X_train").columns})
        all_features = list(set(all_features) | set(globals().get(f"{method}_X_train").columns))

        if model_score > best_model["score"]:
            best_model["model"] = method
            best_model["score"] = model_score
            best_model["confusion_matrix"] = confusion_matrix_result

    print("\n Best model:")
    print(best_model)


# en iyi seçilen yönteme göre daha farklı özellik seçimi kriterleri ile yeniden özellik seçimi, eğitim ve test yapılır
    if "wrapper_feature_model" == best_model["model"]:
        wrapper_best_feature_model_X_train, wrapper_best_feature_model_X_test, best_wrapper_features = Wrapper.feature_selection_rfecv(
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            work_directory=configs["project"]["work_directory"])

        lr.cross_validation(model_name="best_wrapper_feature_model",
                            X_train=wrapper_best_feature_model_X_train,
                            y_train=y_train,
                            scoring=configs["model"]["scoring_metrics"],
                            cv=configs["model"]["k_fold_validation"],
                            l1_ratio=configs["model"]["wrapper_best_feature_model_parameters"][0]["l1_ratio"],
                            c=configs["model"]["wrapper_best_feature_model_parameters"][0]["c"])

        model_score, accuracy, f1, confusion_matrix_result, train_time = lr.train_test_model(model_name="best_wrapper_feature_model",
                                          X_train=wrapper_best_feature_model_X_train,
                                          y_train=y_train,
                                          X_test=wrapper_best_feature_model_X_test,
                                          y_test=y_test,
                                          scoring=configs["model"]["scoring_metrics"],
                                          cv=configs["model"]["k_fold_validation"],
                                          l1_ratio=configs["model"]["wrapper_best_feature_model_parameters"][0]["l1_ratio"],
                                          c=configs["model"]["wrapper_best_feature_model_parameters"][0]["c"])

        all_result.append({"model": "best_wrapper_feature_model" , "feature_number": len(wrapper_best_feature_model_X_train.columns),
                           "score": model_score, "accuracy": accuracy, "f1": f1, "train_time": train_time})

        selected_features.append({"model": "best_wrapper_feature_model", "columns": wrapper_best_feature_model_X_train.columns})
        all_features = list(set(all_features) | set(wrapper_best_feature_model_X_train.columns))

        if model_score > best_model["score"]:
            best_model["model"] = "best_wrapper_feature_model"
            best_model["score"] = model_score
            best_model["confusion_matrix"] = confusion_matrix_result

        print("\n Best modelin yeniden eğitimi sonrası best model:")
        print(best_model)
    elif "filter_feature_model" == best_model["model"]:
        filter_best_feature_model_X_train, filter_best_feature_model_X_test, best_filter_features = Filter.feature_selection_pearson_dynamic(
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            work_directory=configs["project"]["work_directory"],

            )
        lr.cross_validation(model_name="best_filter_feature_model",
                            X_train=filter_best_feature_model_X_train,
                            y_train=y_train,
                            scoring=configs["model"]["scoring_metrics"],
                            cv=configs["model"]["k_fold_validation"],
                            l1_ratio=configs["model"]["filter_best_feature_model_parameters"][0]["l1_ratio"],
                            c=configs["model"]["filter_best_feature_model_parameters"][0]["c"])

        model_score, accuracy, f1, confusion_matrix_result, train_time = lr.train_test_model(model_name="best_filter_feature_model",
                                          X_train=filter_best_feature_model_X_train,
                                          y_train=y_train,
                                          X_test=filter_best_feature_model_X_test,
                                          y_test=y_test,
                                          scoring=configs["model"]["scoring_metrics"],
                                          cv=configs["model"]["k_fold_validation"],
                                          l1_ratio=configs["model"]["filter_best_feature_model_parameters"][0]["l1_ratio"],
                                          c=configs["model"]["filter_best_feature_model_parameters"][0]["c"])

        all_result.append({"model": "best_filter_feature_model" , "feature_number": len(filter_best_feature_model_X_train.columns),
                           "score": model_score, "accuracy": accuracy, "f1": f1, "train_time": train_time})

        selected_features.append({"model": "best_filter_feature_model", "columns": filter_best_feature_model_X_train.columns})
        all_features = list(set(all_features) | set(filter_best_feature_model_X_train.columns))

        if model_score > best_model["score"]:
            best_model["model"] = "best_filter_feature_model"
            best_model["score"] = model_score
            best_model["confusion_matrix"] = confusion_matrix_result

        print("\n Best modelin yeniden eğitimi sonrası best model:")
        print(best_model)
    else:
        raise NotImplemented

    # Tüm yöntemlerin sonuçları kayıt edilir
    all_result_df = pd.DataFrame(all_result)
    all_result_df.to_csv(configs["project"]["work_directory"] + "/Results/AllModelResult.csv", index=False)

    # en iyi yöntemin korelasyon matrisi kaydedilir
    cm.plot_confusion_matrix(model=best_model, work_directory=configs["project"]["work_directory"])

    # tüm yöntemlerde kullanılan özellikler listelenir ve ortak kullanmış özellikler belirlenir.
    selected_columns_comparison = []
    for feature in all_features:
        tmp_row = {"Feature": feature}
        count = 0

        for model_features in selected_features:
            is_present = feature in model_features["columns"]

            tmp_row[model_features["model"]] = '1' if is_present else '0'
            if is_present:
                count += 1
        tmp_row['Ortaklık Sayısı'] = count
        selected_columns_comparison.append(tmp_row)

    selected_columns_comparison_df = pd.DataFrame(selected_columns_comparison)
    selected_columns_comparison_df.to_csv(
        configs["project"]["work_directory"] + "/Results/AllSelectedFeaturesComparison.csv", index=False)

    print("\n Seçilen özellikler ve model bazlı kullanımı: \n", selected_columns_comparison_df)


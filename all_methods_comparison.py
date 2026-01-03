from FeatureSelectionMethods import Embedded, Filter, Wrapper
from Utils import DataReader as dr
from Utils import ConfigHandler as ch


if __name__ == "__main__":
    configs = ch.ConfigParser().read_config()
    X_train, y_train, X_test, y_test = dr.read_train_test_data(configs["project"]["work_directory"])
    filter_data_X_train, filter_data_X_test = Filter.feature_selection_pearson(X_train=X_train,
                                                          y_train=y_train,
                                                          X_test=X_test,
                                                          work_directory=configs["project"]["work_directory"],
                                                          correlation_method=configs["model"]["correlation_method"],
                                                          threshold=configs["model"]["correlation_threshold"],
                                                          top_n_feature=configs["model"]["top_n_feature"])

    wrapper_data_X_train, wrapper_data_X_test = Wrapper.feature_selection_rfe(X_train=X_train,
                                                                              X_test=X_test,
                                                                              y_train=y_train,
                                                                              work_directory=configs["project"]["work_directory"],
                                                                              top_n_feature=configs["model"]["top_n_feature"])

    embedded_data_X_train, embedded_data_X_test = Embedded.feature_selection_rf(X_train=X_train,
                                                                                X_test=X_test,
                                                                                y_train=y_train,
                                                                                work_directory=configs["project"]["work_directory"],
                                                                                top_n_feature=configs["model"]["top_n_feature"])

    a = 1

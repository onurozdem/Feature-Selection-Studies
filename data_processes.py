import pandas as pd
from DataProcesses import DataGetting as dg
from DataProcesses import DataPreprocessing as dp
from DataProcesses import DataSplitter as ds
from Utils import ConfigHandler as ch

def get_data(data_platform, kaggle_data_path, dataset_path, username, key):
    try:
        if data_platform == "kaggle":
            download_path = dataset_path + "/kaggle"
            data_df = dg.KaggleDataGetting(username=username, key=key).get_data(kaggle_data_path=kaggle_data_path,
                                                                                download_path=download_path,
                                                                                datasets_path=dataset_path)
        else:
            raise NotImplementedError

        return data_df
    except Exception as e:
        raise Exception("Data getting error") from e

def preprocess_data(data, drop_features, target_feature, binary_label_threshold):
    try:
        dpc = dp.DataPreprocessing
        dropped_feature_data = dpc.remove_features(data=data,
                                                   drop_features=drop_features)
        labelled_data = dpc.labeling_data_as_binary(data=dropped_feature_data,
                                                    target_feature=target_feature,
                                                    binary_label_threshold=binary_label_threshold)

        return labelled_data
    except Exception as e:
        raise Exception("Data preprocessing error") from e

def split_data(data, target_feature, work_directory, test_rate=0.2):
    try:
        ds.DataSplitter.train_test_split(data=data,
                                         target_feature=target_feature,
                                         work_directory=work_directory,
                                         test_rate=test_rate)
    except Exception as e:
        raise Exception("Data splitting error") from e

if __name__ == "__main__":
    try:
        configs = ch.ConfigParser().read_config()
        data_df = get_data(data_platform=configs["datasets"]["data_platform"],
                           kaggle_data_path=configs["datasets"]["kaggle_dataset_path"],
                           dataset_path=configs["datasets"]["path"],
                           username=configs["kaggle"]["username"],
                           key=configs["kaggle"]["key"])

        processed_data = preprocess_data(data=data_df,
                                         drop_features=configs["datasets"]["drop_features"],
                                         target_feature=configs["datasets"]["target_feature"],
                                         binary_label_threshold=configs["datasets"]["binary_label_threshold"])

        split_data(data=processed_data,
                   target_feature="target_label",
                   work_directory=configs["project"]["work_directory"],
                   test_rate=configs["datasets"]["test_rate"])

    except Exception as e:
        raise e
import pandas as pd
from DataProcesses import DataGetting as dg
from DataProcesses import DataPreprocessing as dp
from DataProcesses import DataSplitter as ds
from Utils import ConfigHandler as ch

def get_data(data_platform, kaggle_data_path, dataset_path, username, key):
    """
    veri çekimini yapan fonksiyon için arayüzdür
    :param data_platform: verinin hangi platformdan çekileceği belirtilir
    :param kaggle_data_path: veri setinin uzantısı paylaşılır
    :param dataset_path: verinin kaydedileceği veri dizini
    :param username: platforma login için kullanıcı adı
    :param key: platform login için alınan key
    :return: çekilmiş veri seti tek bir dataframe olarak döner
    """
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
    """
    gereksiz kolonların silinmesi, ikili sınıflandırma için verinin etiketlenmesi
    :param data: kullanılacak veri seti
    :param drop_features: silinceke özellikler
    :param target_feature: hedef dğeişken
    :param binary_label_threshold: ikili sınıf için özellik içindeki belirlenen eşik değeri
    :return: etiketlenmiş veri döner
    """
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
    """
    veriyi test ve eğitim kümelerine ayırır
    :param data: kullanılacak tüm veri seti
    :param target_feature: hedef değişken
    :param work_directory: projenin çalıştığı dizin
    :param test_rate: test kümesinin oranı
    :return: parçalanmış veri döner
    """
    try:
        ds.DataSplitter.train_test_split(data=data,
                                         target_feature=target_feature,
                                         work_directory=work_directory,
                                         test_rate=test_rate)
    except Exception as e:
        raise Exception("Data splitting error") from e

if __name__ == "__main__":
    try:
        # ayarları okur
        configs = ch.ConfigParser().read_config()
        # veriyi çeken fonksiyonu tetikler
        data_df = get_data(data_platform=configs["datasets"]["data_platform"],
                           kaggle_data_path=configs["datasets"]["kaggle_dataset_path"],
                           dataset_path=configs["datasets"]["path"],
                           username=configs["kaggle"]["username"],
                           key=configs["kaggle"]["key"])

        # belirlenen ön işleme adımlarını tetikler
        processed_data = preprocess_data(data=data_df,
                                         drop_features=configs["datasets"]["drop_features"],
                                         target_feature=configs["datasets"]["target_feature"],
                                         binary_label_threshold=configs["datasets"]["binary_label_threshold"])

        #veriyi eğitim test olarak hedef değişkenleri de ayırarak parçalar
        split_data(data=processed_data,
                   target_feature="target_label",
                   work_directory=configs["project"]["work_directory"],
                   test_rate=configs["datasets"]["test_rate"])

    except Exception as e:
        raise e
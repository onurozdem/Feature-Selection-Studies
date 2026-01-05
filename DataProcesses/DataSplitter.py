import numpy as np
from sklearn.model_selection import train_test_split


class DataSplitter:

    @staticmethod
    def train_test_split(data, target_feature, work_directory, test_rate=0.2):
        """"
        veri setini belirlenen oranlarda eğitim ve test için bölnen fonksiyondur
        :param data: işlem yapılmak istenen veri seti
        :param target_feature hedef değişken kolonunun adı
        :param work_directory projenin çalıştığı dizin
        :param test_rate eğitim kümesinin oransal büyüklüğü
        """
        y = data[target_feature]
        X = data.drop(target_feature, axis=1)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_rate, random_state=42)

        X_train.to_csv(work_directory + "/Datasets/X_train.csv")
        y_train.to_csv(work_directory + "/Datasets/y_train.csv")
        X_test.to_csv(work_directory + "/Datasets/X_test.csv")
        y_test.to_csv(work_directory + "/Datasets/y_test.csv")

        return X_train, X_test, y_train, y_test

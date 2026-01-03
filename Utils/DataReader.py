import pandas as pd

def read_train_test_data(work_directory):
    """
    numpy olarak kaydedilmiş eğitim ve test verilerinin okunup modele hazır hale getirildiği fonksiyon
    :param work_directory: config dosyasından gelen projenin çalışma dizini
    :return: eğitim ve test veri setlerinin tensorflow tensörü olarak döndürür
    """
    X_train = pd.read_csv(work_directory + "/Datasets/X_train.csv", index_col=0)
    y_train = pd.read_csv(work_directory + "/Datasets/y_train.csv", index_col=0)
    X_test = pd.read_csv(work_directory + "/Datasets/X_test.csv", index_col=0)
    y_test = pd.read_csv(work_directory + "/Datasets/y_test.csv", index_col=0)

    return X_train, y_train, X_test, y_test
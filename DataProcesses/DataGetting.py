import pandas as pd
import os


class KaggleDataGetting:
    """"Kaggle Veri Setlerinin çekminde kullanımak üzere geliştirilmiştir. Proje ayar dosyasında kaggle key tanımlanmalıdır"""
    def __init__(self, username, key):
        os.environ['KAGGLE_USERNAME'] = username
        os.environ['KAGGLE_KEY'] = key

    def get_data(self, kaggle_data_path, download_path, datasets_path):
        """
        kaggle sitesinden hazır veri setleri çekmek için ve projenin Datasets dizinine kaydetmek için geliştirilmiş fonksiyondur.
        :param kaggle_data_path: kaggle üzerindeki verinin yolu
        :param download_path: geçici olarak kaggle zip lerinin çıkacağı dizin
        :param datasets_path: kalıcı olarak veri setinin kaydedileceği dizin
        :return: beliritlen kaggle hazır veri setini data frame olarak döner
        """
        # kaggle ayarları gerektiği için importtan önce burada yapıldı import işlemi
        import kaggle

        print("Veri indiriliyor: ", kaggle_data_path)

        # Veriyi indir ve zip'ten çıkaralım
        kaggle.api.dataset_download_files(
            kaggle_data_path,
            path=download_path,
            unzip=True
        )

        generic_file = os.path.join(datasets_path, "dataset.csv")
        # Dosyayı indirildiği yerden platform bağımsız genel dizine taşıma işlemi
        for root, dirs, files in os.walk(download_path):
            for file in files:
                if file.endswith(".csv"):
                    download_file = os.path.join(root, file)
                    os.rename(download_file, generic_file)
                    #os.remove(download_file)
                    print("Çıkarılan Dosyanın Konumu Genel Dizine Taşınmıştır")
                    file_found = True
                    break
            if file_found:
                break

        return pd.read_csv(generic_file, delimiter=", ")

class DataPreprocessing:
    """"Çalışmadaki veri ön işleme adımlarının bir araya getirildiği sınıftır"""

    @staticmethod
    def remove_features(data, drop_features=[]):
        """"
        veri setinden çıkarılmak istenen kolonları fataframeden çıkarır
        :param data: dataframe işlem yapılması istenen veri seti
        :param drop_features: liste veri setinden çıkarılacak kolonlar"""
        if len(drop_features) > 0:
            data = data.drop(columns=drop_features)
        else:
            raise "No features to remove"
        return data

    @staticmethod
    def labeling_data_as_binary(data, target_feature, binary_label_threshold=1400):
        """
        hedef değişken üzerinde belirlenen bir threshold değerine göre ikili etiketleme yapan fonksiyondur
        :param data: işlem yapılması istenen veri seti
        :param target_feature: hedef değişken
        :param binary_label_threshold: ikili etiketleme yapmak için kolondaki eşik değeri
        :return:
        """
        data['target_label'] = (data[target_feature] >= binary_label_threshold).astype(int)
        data = data.drop(columns=[target_feature])

        return data
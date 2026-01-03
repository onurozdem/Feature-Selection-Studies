class DataPreprocessing:

    @staticmethod
    def remove_features(data, drop_features=[]):
        if len(drop_features) > 0:
            data = data.drop(columns=drop_features)
        else:
            raise "No features to remove"
        return data

    @staticmethod
    def labeling_data_as_binary(data, target_feature, binary_label_threshold=1400):
        data['target_label'] = (data[target_feature] >= binary_label_threshold).astype(int)
        data = data.drop(columns=[target_feature])

        return data
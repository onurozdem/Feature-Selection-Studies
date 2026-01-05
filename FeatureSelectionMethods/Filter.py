import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt


def feature_selection_pearson(X_train, y_train, X_test, work_directory, correlation_method="pearson", threshold=0.85, top_n_feature=15):
    """
    korelasyona dayalı belirlenen katsayı yöntemi(varsayılan pearson) ile belirlenen eşik değerinden fazla ilişkili kolonları veri setinden çıkarır ve sonrasında hedef değişkene göre en önemli belirlenen sayıdaki kolonun seçimini sağlar.
    :param X_train: EĞitim verisi
    :param y_train: eğitim hedef verisi
    :param X_test: test verisi
    :param work_directory: projenin çalıştığı dizin
    :param correlation_method korelasyon methodu
    :param threshold yüksek ilişkili kolonlar için belirlenen eşik değeri
    :param top_n_feature: kaç özellik çıktı elde edilmek isteniyor
    """


    # korelasyon görselleştirmesi
    plt.figure(figsize=(50, 16))
    sns.heatmap(X_train.corr(method=correlation_method), annot=True, fmt=".2f", cmap='coolwarm')
    #plt.show()
    plt.savefig(work_directory + "/Results/AllFeaturesCorrelation.png")

    # tüm veri kümseinde korelasyon kontorlü
    all_features_correlation_matrix = X_train.corr(method=correlation_method).abs()

    # Matrisin bir bölgesini almak için
    half_matrix = all_features_correlation_matrix.where(np.triu(np.ones(all_features_correlation_matrix.shape), k=1).astype(bool))

    # Belirlenen eşik değerinden yüksek korelasyona sahip kolonları bul
    eliminate_columns = [column for column in half_matrix.columns if any(half_matrix[column] > threshold)]

    print(f"\nYüksek korelasyon nedeniyle elenen özellik sayısı: {len(eliminate_columns)}")
    print(f"Elenenler: {eliminate_columns}")

    # Bu kolonları veri setinden düşür
    X_filtered = X_train.drop(columns=eliminate_columns)

    # hedef değişken ile en iyi çalışan özellikleri seçme
    target_correlations = X_filtered.corrwith(y_train.squeeze(), method=correlation_method).abs().sort_values(ascending=False)

    # en yüksek skora sahip ilk 15 özelliği al
    top_selected_n_features = target_correlations.head(top_n_feature).index.tolist()

    print(f"Filter Method Pearson, Seçilen En İyi {top_n_feature} Özellik:")
    print(top_selected_n_features)

    # veri setlerini atar ve kaydeder
    result_X_train = X_train[top_selected_n_features]
    result_X_test = X_test[top_selected_n_features]

    result_X_train.to_csv(work_directory + "/Datasets/FilterMethodXTrainData.csv")
    result_X_test.to_csv(work_directory + "/Datasets/FilterMethodXTestData.csv")

    return result_X_train, result_X_test, top_selected_n_features



def feature_selection_pearson_dynamic(X_train, y_train, X_test, work_directory, correlation_method="pearson",
                                      feature_threshold=0.85, selection_strategy='mean'):
    """
    korelasyona dayalı belirlenen katsayı yöntemi(varsayılan pearson) ile belirlenen eşik değerinden fazla ilişkili kolonları veri setinden çıkarır ve sonrasında hedef değişkene göre belirlenen selection methoduna göre kolonlar seçer
    :param X_train: EĞitim verisi
    :param y_train: eğitim hedef verisi
    :param X_test: test verisi
    :param work_directory: projenin çalıştığı dizin
    :param correlation_method korelasyon methodu
    :param feature_threshold yüksek ilişkili kolonlar için belirlenen eşik değeri
    :param selection_strategy: özellikleri seçerken baz alınacak stratejiyi belirler
    """

    print(f">> Pearson Korelasyonu ile Dinamik Seçim Başlıyor ({selection_strategy})...")

    #korelasyon amtrisi
    corr_matrix = X_train.corr(method=correlation_method).abs()

    # matrisin bir bölgesi
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    # Eşik değerinden yüksek olan kolonları bul
    to_drop = [column for column in upper.columns if any(upper[column] > feature_threshold)]

    print(f"\nYüksek korelasyon nedeniyle elenen özellik sayısı:: {len(to_drop)}")

    # Veri setinden düşür
    X_filtered = X_train.drop(columns=to_drop)

    # hedef dğeişkene göre belirlenen startejide özellik seçimi
    target_correlations = X_filtered.corrwith(y_train.squeeze(), method=correlation_method).abs().sort_values(
        ascending=False)

    # dinamik eşik belirleme
    if selection_strategy == 'mean':
        # Ortalamadan daha yüksek ilişkisi olanları al
        cutoff_value = target_correlations.mean()

    elif selection_strategy == 'median':
        # Medyandan daha yüksek olanları al
        cutoff_value = target_correlations.median()
    else:
        # Manuel bir değer verilirse (Örn: 0.05)
        cutoff_value = float(selection_strategy)

    # eşik değerini geçenleri filtrele
    selected_features_series = target_correlations[target_correlations > cutoff_value]

    # Eğer hiçbiri geçemezse en kötü 1 tane al
    if selected_features_series.empty:
        top_selected_features = [target_correlations.index[0]]
    else:
        top_selected_features = selected_features_series.index.tolist()


    print(f"Dinamik Filter Method Pearson, Seçilen En İyi {len(top_selected_features)} Özellik:")
    print(top_selected_features)

    # veri setlerini atar ve kaydeder
    result_X_train = X_train[top_selected_features]
    result_X_test = X_test[top_selected_features]

    result_X_train.to_csv(work_directory + "/Datasets/FilterMethodDynamicXTrain.csv", index=False)
    result_X_test.to_csv(work_directory + "/Datasets/FilterMethodDynamicXTest.csv", index=False)

    return result_X_train, result_X_test, top_selected_features
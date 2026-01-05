# Feature-Selection-Studies

## Açıklama
Makine Öğrenmesi (BLM5110) dersi kapsamında scikitlearn kullanılarak geliştirilen özellik seçimi ile birlikte n-fold cross validtiaon ile eğitimi takip edilen ve lojistik regresyon ile eğitimi gerçekleştirilen ikili sınıflandırma modeli.

## Gereklilikler
Bu proje Python 3.12.12 ile geliştirilmiştir.
kütüphane kurulumları projenin ana dizininde yer alan requirements.txt ile ```pip install -r requirements.txt``` komutuyla sağlanmaktadır.


## Kabuller
Bu proje sadece bir kaggle veri seti ile birlikte çalışmaktadır. Başka veri setleri kullanılacaksa bir dosya içerisinde toplanıp train, validation ve test veri setleri ayrımı oranları ile belirtilmelidir ya da DataGetting sınıfının içine ilgili geliştirme yapılmalıdır.

Kaggle username ve token bilgisi projenin çalışması için project_config.yaml dosyasında belirtilmelidir.

Korelasyon adımında mutlak değer kullanıldı. Şiddeti önemli çünkü, ilk elerken y ye göre korelasyona bakmadık benzer özellikleri elemek amaçlı elimizde kalan birbirine benzemeyen özellkler arasından hedef dğeişkene göre korelasyonlar hesaplayıp ona göre 15 değişken seçimi yapıldı

veri setinde gözle görülür bir dengesizlik yok bu sebeple stratifiedkfold yerine düz kfold kullanıldı. ödevde istenen ister 4 eğitim bir validasyon şeklinde bu kfold un default özelliği.

Projenin ayarları çalıştırmadan önce project_config.yaml üzerinden değiştirilebilir.

## Çalıştırma
Verinin çekilip, ön işlenmesi ve eğitim test için parçalanması amaçlı ilk olarak:

```python data_processes.py```

komutu çalıştırılır.


Sonrasında, cross validation ve yöntemlerin eğitilip test edilmesi için:

```python all_methods_comparison.py```

komutu çalıştırılır.


## Dosya Yapısı
```
 |- DataProcesses/
    |- DataGetting.py
    |- DataPreprocessing.py
    |- DataSplitter.py
 |- Datasets/
    |- kaggle/
 |- Evaluation
    |- ConfusionMatrix.py
 |- FeatureSelectionMethods
    |- Embedded.py
    |- Filter.py
    |- Wrapper.py
 |- Models
    |- LogisticRegression.py
 |- Report
    |- AllSelectedFeatures.png
    |- OnurOzdemirMakinaOgrenmesiOdev2Raporu.pdf
    |- TargetFeatureDist.png
 |- Results
 |- Utils  
    |- config_parser.py
    |- data_reader.py
    |- dataset_rate_control.py

 |- .gitignore
 |- all_methods_comparison.py
 |- data_processes.py
 |- project_config.yaml
 |- README.md
 |- requirements.txt
```
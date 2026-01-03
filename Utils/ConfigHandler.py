import yaml
from pathlib import Path
from Utils import DatasetSplitRateControl as dsrc


class ConfigParser:
    def __init__(self):
        path = Path("./")
        self.work_directory = str(path.parent.absolute())
        print(self.work_directory)

    def read_config(self):
        """
        project_config.yaml dosyasını okuyup parçlayan ve dinamik şekilde proje klasörünü alan fonksiyondur.
        :return: okunan ve hazırlanan ayar değerleri geri döndürülür.
        """
        with open(self.work_directory + "/project_config.yaml") as stream:
            try:
                configs = yaml.safe_load(stream)
                configs["project"]["work_directory"] = self.work_directory
                configs["datasets"]["path"] = self.work_directory + "/" + configs["datasets"]["path"]

                print("Configs read successfully")
                dsrc.DatasetSplitRateControl(configs["datasets"]["train_rate"],
                                             configs["datasets"]["test_rate"]).dataset_rate_check()
            except Exception as e:
                raise(e)

        return configs
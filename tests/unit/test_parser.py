import yaml
import os

from credit.parser import credit_main_parser
from tests import REPO_ROOT, TESTS_DIR

TEST_FILE_DIR = str(TESTS_DIR)
CONFIG_FILE_DIR = str(REPO_ROOT / "config")


def test_main_parser():
    config = os.path.join(CONFIG_FILE_DIR, "example-v2026.1.0.yml")
    with open(config) as cf:
        conf = yaml.load(cf, Loader=yaml.FullLoader)

    conf = credit_main_parser(conf, print_summary=True)  # parser will copy model configs to post_conf


if __name__ == "__main__":
    pass

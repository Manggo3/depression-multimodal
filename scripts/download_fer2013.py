"""下载 FER2013 数据集"""
import os
import urllib.request
import zipfile
from pathlib import Path

# FER2013 数据集 URL
FER2013_URL = "https://www.dropbox.com/s/dx0qvber20g95vv/fer2013.csv.zip?dl=1"

def download_fer2013():
    """下载 FER2013 数据集"""
    output_dir = Path("datasets/fer2013")
    output_dir.mkdir(parents=True, exist_ok=True)

    zip_file = output_dir / "fer2013.csv.zip"
    csv_file = output_dir / "fer2013.csv"

    if csv_file.exists():
        print("FER2013 已存在，跳过下载")
        return

    print("下载 FER2013 数据集...")
    try:
        urllib.request.urlretrieve(FER2013_URL, str(zip_file))
        print("下载完成，解压中...")

        with zipfile.ZipFile(str(zip_file), 'r') as zip_ref:
            zip_ref.extractall(str(output_dir))

        zip_file.unlink()
        print("解压完成！")
        print(f"数据集位置: {csv_file.resolve()}")
    except Exception as e:
        print(f"下载失败: {e}")
        print("请手动下载 FER2013 数据集：")
        print("1. 访问 https://www.kaggle.com/datasets/msambare/fer2013")
        print("2. 下载 fer2013.csv 文件")
        print("3. 放到 datasets/fer2013/ 目录下")

if __name__ == "__main__":
    download_fer2013()

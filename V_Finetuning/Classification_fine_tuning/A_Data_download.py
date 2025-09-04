import pandas as pd
import urllib.request
import ssl
import zipfile
import os
from pathlib import Path

url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
zip_path = "sms_spam_collection.zip"  # Where to save the downloaded zip file
extracted_path = 'sms_spam_collection'  # Extraction folder
data_file_path = Path(extracted_path) / "SMSSpamCollection.tsv"


#The final path where you want the extracted dataset to be saved


# noinspection PyShadowingNames
def download_and_unzip_data(url, zip_path, extracted_path, data_file_path):
    if data_file_path.exists():
        print(f'{data_file_path} already exists, skipping the download')
        return

    # Create an unverified SSL context
    ssl_context = ssl._create_unverified_context()
    # Creates an SSL context that ignores certificate verification errors.

    #Downloading
    with urllib.request.urlopen(url=url, context=ssl_context) as response:
        with open(zip_path, 'wb') as out_file:
            out_file.write(response.read())

    # Unzipping the downloaded file
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extracted_path)

    # add.tsv file extension
    original_file_path = Path(extracted_path) / "SMSSpamCollection"
    os.rename(original_file_path, data_file_path)
    print(f"File downloaded and saved as {data_file_path}")

    # A .tsv file is a type of text file used to store data in a table format.
    # TSV stands for Tab-Separated Values. Just like CSV


download_and_unzip_data(url, zip_path, extracted_path, data_file_path)

df = pd.read_csv(data_file_path, names=['Label', 'Text'], header=None, sep='\t')


# print(df['Label'].value_counts())

# For simplicity, create a balanced dataset that is 50% of each label. Divide the Balanced DF into 70% for training,
# 20% testing and 10% for validation


def balanced_data_Set(data):
    spam = data[data['Label'] == 'spam'].shape[0]  # 747 Instances

    # select random ham spamples of size = spam
    ham_subset = data[data['Label'] == 'ham'].sample(spam, random_state=123)

    # Combine ham "subset" with "spam"
    balanced_data = pd.concat([data[data['Label'] == 'spam'], ham_subset])

    return balanced_data


balanced_data = balanced_data_Set(df)
print(balanced_data['Label'].value_counts())

balanced_data['Label'] = balanced_data['Label'].map({'ham': 0, 'spam': 1})


def split_data(df, training, validation):
    # Shuffle the entire DataFrame
    df = df.sample(frac=1, random_state=123).reset_index(drop=True)

    # Calculate split indices
    training_split = int(len(df) * training)
    validation_split = training_split + int(len(df) * validation)

    # split the data
    training_data = df[:training_split]
    validation_data = df[training_split:validation_split]
    test_data = df[validation_split:]

    return training_data, validation_data, test_data


train_df, validation_df, test_df = split_data(balanced_data, 0.7, 0.1)

print(len(train_df), len(validation_df), len(test_df))

train_df.to_csv("train.csv", index=None)
validation_df.to_csv("validation.csv", index=None)
test_df.to_csv("test.csv", index=None)

#The following code implements and executes a function to download this dataset, which is a relatively small file,
# only 204KB in size, in JSON format. JSON, or JavaScript Object Notation, mirrors the structure of Python dictionaries,
# providing a simple structure for data interchange that is both human-readable and machine-friendly.

import json
import os
import urllib, urllib.request
import ssl


def download_and_load_file(filepath, url):
    ssl_context = ssl.create_default_context()
    ssl_context.check_hostname = False
    ssl_context.verify_mode = ssl.CERT_NONE

    if not os.path.exists(filepath):
        with urllib.request.urlopen(url, context=ssl_context) as response:
            text_data = response.read().decode('utf-8')
        with open(filepath, 'w', encoding='utf-8') as file:
            file.write(text_data)
            print('File Downloaded and saved')
    else:
        with open(filepath, 'r', encoding='utf-8') as file:
            text_data = file.read()
            print('File already exists, loaded the file as text data...')

    with open(filepath, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data

file_path = "instruction-data.json"
url = ("https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch07/01_main-chapter-code/instruction-data.json")
data = download_and_load_file(file_path, url)
# print("Number of entries:", len(data))
#print(data[50])

##################################Converting instruction into Alpaca format#####################################

def formatting_prompt_template(entry):
    instruction_text = (f'Below is an instruction that describes a task.'
                        f'Write a response that appropriately complete the request'
                        f'\n\n###Instruction:\n{entry['instruction']}')

    input_text = f"\n\n###Input:\n{entry['input']}" if entry['input'] else ""
    return instruction_text + input_text


model_input = formatting_prompt_template(data[50])
desired_response = f'\n\n###Response:\n{data[50]['output']}'
#print(model_input + desired_response)

model_input1 = formatting_prompt_template(data[999])  # when there is no further context shared
desired_response1 = f'\n\n###Response\n{data[999]['output']}'
#print(model_input1 + desired_response1)

#==================Splitting Dataset into Train_Test_Validation==============================
train_portion = int(len(data) * 0.85)
test_portion = int(len(data) * 0.10)
val_portion = len(data) - train_portion - test_portion

train_data = data[:train_portion]
test_data = data[train_portion:train_portion + test_portion]
val_data = data[train_portion + test_portion:]

#print(len(train_data), len(test_data), len(val_data))


#=============Organising data into training batches=====================
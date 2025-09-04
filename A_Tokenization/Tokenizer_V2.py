"""
This version has the provision to address the tokens which is not in the trained vocabulary <|unk|>.
Class also incorporates end of the text token <|endoftext|> which is a marker used to indicate start of the data from new source
Example: if we are combining text from multiple sources, we need to know which data is coming fromw hich source
Usually all of the data is NOT collected into one source

Special context tokens = tokens which were not in the training dataset
Idea is to list the words which are not in dictionary as last entry with the key <|unkn|>
"""

import re
class SimpleTokenizer_V2:
    def __init__(self):
        with open(r"C:\Users\vijay\Data Science and Machine Learning\DATA\the-verdict.txt",encoding='utf-8') as f:
            text = f.read()

        split_words = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        strip_spaces = [item.strip() for item in split_words if item.strip()]
        all_words = sorted(set(strip_spaces))
        all_words.extend(['<|unk|>', '<|endOfText|>'])
        vocabulary = {token: id for id, token in enumerate(all_words)}

        self.str_to_int = vocabulary
        self.int_to_str = {v:k for k,v in vocabulary.items()}

    def encode(self,data):
        preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)',data)
        preprocessed = [item.strip() for item in preprocessed if item and item.strip()]
        preprocessed = [item if item in self.str_to_int
                        else "<|unk|>" for item in preprocessed]
        ids = [self.str_to_int[s] for s in preprocessed]
        print('Text encoded successfully')
        return ids

    def decode(self, ids):
        output_text = " ".join([self.int_to_str[i] for i in ids])
        input_text = re.sub(r'\s+([<.?/!>`&:;"\'@])', r'\1', output_text)# replace spaces before the punctuations
        return output_text
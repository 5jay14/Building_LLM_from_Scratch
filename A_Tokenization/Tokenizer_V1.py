"""
The class will have an encode method that splits text into tokens and carries out the string-to-integer mapping
to produce token IDs via the vocabulary.

In addition, we implement a decode method that carries out the reverse integer-to-string mapping to convert the
token IDs back into text.

Step 1: Store the vocabulary as a class attribute for access in the encode and decode methods
Step 2: Create an inverse vocabulary that maps token IDs back to the original text tokens
Step 3: Process input text into token IDs
Step 4: Convert token IDs back into text
Step 5: Replace spaces before the specified punctuation
"""
import re
class SimpleTokenizer_V1:
    def __init__(self,vocabulary): # this method is called by default when this class in called
        self.str_to_int = vocabulary
        self.int_to_str = {i:s for s, i in vocabulary.items()}

    def encode(self,text):
        preprocessed = re.split(r'([<.?/!>`&:;"\'@]) |--|\s')
        preprocessed = [items for items in preprocessed if items.strip()]
        ids = [self.str_to_int[s] for s in preprocessed]
        return ids

    def decode(self, ids):
        text = " ".join([self.int_to_str[i] for i in ids])
        text = re.sub(r'\s+([<.?/!>`&:;"\'@])', r'\1', text)# replace spaces before the punctuations
        return text











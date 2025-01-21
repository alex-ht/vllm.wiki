# 範例程式
```python
from transformers import LlamaTokenizer, AutoTokenizer
from vllm import LLM, SamplingParams
from vllm import ModelRegistry
import torch
from PIL import Image
import librosa


model_name = "ocisd4/multi-modal-llama-ocis"
print(f"{model_name=}")
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
audio_count = 1
messages = [dict(role='system', content="You are a travel expert who can accurately analyze the attractions in the pictures. All conversations should be conducted in Traditional Chinese."),
            dict(role='user', content="<|image|><|begin_of_audio|><|reserved_special_token_0|><|end_of_audio|>")]
prompt = tokenizer.apply_chat_template(messages,
                                       tokenize=False,
                                       add_generation_prompt=True)

llm = LLM(model=model_name,
          max_model_len=4096,
          max_num_seqs=4,
          enforce_eager=True,
          dtype='float16',
          tensor_parallel_size=8,
          trust_remote_code=True)

stop_token_ids = None
sampling_params = SamplingParams(temperature=0,
                                 max_tokens=128,
                                 stop_token_ids=stop_token_ids)

image = Image.open("/home/u9824269/LLM/mllama3/test_data/三仙台-2.jpg")
audio = librosa.load("/home/u9824269/LLM/mllama3/test.wav", sr=None)
inputs = {"prompt": prompt, 'multi_modal_data': {"image": image, "audio": [audio]}}
outputs = llm.generate(inputs, sampling_params=sampling_params)
print(f"{prompt=}")
for o in outputs:
    generated_text = o.outputs[0].text
    print(generated_text)

```
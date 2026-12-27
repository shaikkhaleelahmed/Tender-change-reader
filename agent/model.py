"""Local greedy FLAN-T5 decoding with exact tokenizer usage. No model service."""
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from weights import ROOT, verify

class Flan:
    name = 'google/flan-t5-small'
    def __init__(self):
        verify()
        self.tokenizer = Tokenizer.from_file(str(ROOT/'tokenizer.json'))
        config = ort.SessionOptions()
        config.intra_op_num_threads = 1
        config.inter_op_num_threads = 1
        config.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        def session(which):
            return ort.InferenceSession(str(ROOT/(which+'_model_quantized.onnx')),
                config, providers=['CPUExecutionProvider'])
        self.encoder, self.decoder = session('encoder'),session('decoder')

    def infer(self, prompt, max_new=4):
        ids = self.tokenizer.encode(prompt).ids
        if len(ids)>512: raise ValueError('Input exceeds the 512-token context. Route to review.')
        matrix=np.asarray([ids], dtype=np.int64)
        mask=np.ones_like(matrix)
        state=self.encoder.run(['last_hidden_state'],{'input_ids':matrix,'attention_mask':mask})[0]
        output=[]
        for _ in range(max_new):
            result=self.decoder.run(['logits'],{'input_ids':np.asarray([[0]+output],dtype=np.int64),
                'encoder_hidden_states':state,'encoder_attention_mask':mask})[0]
            token=int(np.argmax(result[0,-1]))
            output.append(token)
            if token==1:break
        return dict(answer=self.tokenizer.decode(output,skip_special_tokens=True).strip(),
                    input_tokens=len(ids),output_tokens=len(output),eos=output[-1]==1)

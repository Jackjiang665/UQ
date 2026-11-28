"""LLaVA adapter reuses validated attention/masking mechanics, preserves cache EOS."""
import hashlib
import torch
from aligned_qwen import AlignedQwen,forward_record
from lvlm.llava import LLaVA
from transformers import AutoProcessor,AutoImageProcessor,LlavaForConditionalGeneration


def load_processor(path):
    # Public wrapper uses the default fast tokenizer. Pin only CLIP image
    # preprocessing to the checkpoint-era slow processor, independently.
    processor=AutoProcessor.from_pretrained(path,local_files_only=True,use_fast=True)
    processor.image_processor=AutoImageProcessor.from_pretrained(path,local_files_only=True,use_fast=False)
    return processor


class AlignedLlava(AlignedQwen):
    def build_model(self):
        self.model=LlavaForConditionalGeneration.from_pretrained(self.cfg["model_path"],local_files_only=True,
            torch_dtype=torch.float16,attn_implementation="eager",low_cpu_mem_usage=True,device_map={"":0})
        self.model.eval()
        self.processor=load_processor(self.cfg["model_path"])
        self.tokenizer=self.processor.tokenizer

    def _prepare_inputs(self,image,question):
        return LLaVA._prepare_inputs(self,image,question)[0]

    def cache_answer(self,image,entry):
        question=entry["question"]
        inputs=self._prepare_inputs(image,question)
        ids=torch.tensor(entry["generated_ids"],dtype=torch.long,device=self.device)
        assert ids.ndim==2 and ids.shape[0]==1 and ids.shape[1]>0
        decoded=self.processor.decode(ids[0],skip_special_tokens=True,clean_up_tokenization_spaces=False)
        assert decoded.strip()==entry["ans"].strip(),"cache token IDs incompatible with tokenizer"
        self.generation={"raw_ids":ids.cpu().tolist(),"scored_ids":ids.cpu().tolist(),
            "prompt_ids":inputs.input_ids.cpu().tolist(),
            "pixel_values_sha256":hashlib.sha256(inputs.pixel_values.cpu().numpy().tobytes()).hexdigest(),
            "removed_actual_termination_ids":[[]],"termination":"author cache, EOS preserved as public LLaVA wrapper",
            "tokens":self.tokenizer.convert_ids_to_tokens(ids[0].tolist())}
        return entry["ans"],ids

    def get_logits(self,image,question,generated_ids):
        inputs=self._prepare_inputs(image,question)
        assert inputs.input_ids.cpu().tolist()==self.generation["prompt_ids"]
        assert hashlib.sha256(inputs.pixel_values.cpu().numpy().tobytes()).hexdigest()==self.generation["pixel_values_sha256"]
        p=inputs.input_ids.shape[1]
        full=torch.cat([inputs.input_ids,generated_ids],-1)
        mask=torch.cat([inputs.attention_mask,torch.ones_like(generated_ids)],-1)
        vision=(full[0]==self.model.config.image_token_index).nonzero(as_tuple=True)[0]
        expected=(inputs.pixel_values.shape[-2]//self.model.config.vision_config.patch_size)*(inputs.pixel_values.shape[-1]//self.model.config.vision_config.patch_size)
        if self.model.config.vision_feature_select_strategy=="full":
            expected+=1
        assert vision.numel()==expected
        assert torch.equal(vision,torch.arange(vision[0],vision[-1]+1,device=vision.device))
        positions=torch.arange(full.shape[1],device=full.device)[None,:]
        kwargs={"input_ids":full,"attention_mask":mask,"position_ids":positions,"pixel_values":inputs.pixel_values}
        logits,evidence=forward_record(self.model,kwargs,p,vision,(self.cfg["layer_start"],self.cfg["layer_end"]))
        evidence["salience"]=evidence["salience"].to(torch.float16)  # native author LLaVA top-K dtype
        self.context={"kwargs":kwargs,"p":p,"vision":vision,"baseline":logits,"original_evidence":evidence}
        return logits

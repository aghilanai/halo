import json,sys
from pathlib import Path
from trl import SFTConfig
from halo.configs.parser import HaloArgumentParser
from halo.configs.sft import SFTScriptArguments
from halo.configs.script_arguments import ModelArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from ruamel.yaml import YAML
p=Path('/draft/competition/reproduction/gptoss-ragged-fullgc.yaml')
values=YAML(typ='safe').load(p.read_text())
assert 'gptoss_expert_unpadding' not in values
# Schema/constructor compatibility only, no model or GPU launch. CPU selection
# avoids TrainingArguments attempting GPU bf16 validation in this CPU-only probe.
values['use_cpu']=True
objects=HaloArgumentParser((SFTScriptArguments,SFTConfig,ModelArguments,ParallelismArguments)).parse_dict(values)
print(json.dumps({'status':'passed','scope':'Common actual YAML keys/types and dataclass construction; use_cpu=True diagnostic override only; no training proof','types':[type(x).__name__ for x in objects],'gradient_checkpointing':objects[1].gradient_checkpointing,'max_length':objects[1].max_length,'new_key_absent':True}))

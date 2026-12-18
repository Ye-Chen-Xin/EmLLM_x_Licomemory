#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
for e in lico-core em-ref; do
 py="$PWD/.envs/$e/bin/python"
 echo "$e"
 "$py" -m pip check
 "$py" -c 'import sys, torch,transformers,accelerate,numpy;print(sys.version,torch.__version__,transformers.__version__,accelerate.__version__,numpy.__version__,"CUDA",torch.cuda.device_count())'
done
"$PY" -c 'import sentence_transformers,openai;print(sentence_transformers.__version__,openai.__version__)'
PYTHONPATH=../documents/EM-LLM-model-main .envs/em-ref/bin/python -c 'from em_llm import patch_hf;print("EM import OK")'

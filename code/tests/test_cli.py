import subprocess, sys, json, os
from pathlib import Path
import pytest
import yaml
from lico_events.common import load


@pytest.mark.parametrize(
    "config_file,profile,modes,token_count",
    [
        ("server.yaml", "llama3_8b_inst", ["SM"], 150),
        ("q25_fixed.yaml", "q25_7b_inst", ["S", "SM", "SC"], 152),
    ],
)
def test_cli(tmp_path, config_file, profile, modes, token_count):
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    from tokenizers import Tokenizer, models, pre_tokenizers

    local = tmp_path / "temp"
    tok = Tokenizer(
        models.WordLevel({"A": 0, ":": 1, "x": 2, "y": 3, "[UNK]": 4}, unk_token="[UNK]")
    )
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="[UNK]", chat_template="{{messages[0]['content']}}"
    )
    fast.save_pretrained(local)
    LlamaForCausalLM(
        LlamaConfig(
            hidden_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            intermediate_size=32,
            vocab_size=8,
        )
    ).save_pretrained(local)
    config = yaml.safe_load((Path("configs") / config_file).read_text())
    assert config["segment"]["profile"] == profile and config["segment"]["modes"] == modes
    config["runtime"]["dtype"] = "float32"
    config["profiles"][profile] = dict(id="fixture/Instruct", path=str(local))
    config["segment"]["layer_policy"] = "relative_20_of_32"
    if config_file == "q25_fixed.yaml":
        config["segment"].update(exc_block_size=32, n_local=64)
    config["dataset"]["root"] = str(tmp_path / "input.json")
    config["output"] = str(tmp_path / "out")
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(config))
    Path(config["dataset"]["root"]).write_text(
        json.dumps(
            [
                dict(
                    conversation=dict(
                        session_1=[dict(speaker="A", text="x y " * 75, dia_id="D1:1")], session_2=[]
                    ),
                    qa=[],
                )
            ]
        )
    )
    env = dict(os.environ, CONFIG=str(path), CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
    env.pop("PROFILE", None)
    subprocess.run(["bash", "scripts/pilot.sh"], env=env, check=True)
    local.rename(tmp_path / "removed")
    subprocess.run(["bash", "scripts/replay_only.sh"], env=env, check=True)
    root = tmp_path / "out/c0"
    assert {p.parent.name for p in (root / "segment" / profile).glob("*/_SUCCESS")} == set(modes)
    for mode in modes:
        p = root / "segment" / profile / mode
        first, empty = load(p)["data"]
        assert len(first["tokens"]) == token_count
        if config_file == "server.yaml":
            assert first["update_ends"] == [token_count]
            assert empty["update_ends"] == []
            assert empty["context_start"] == empty["context_end"] == token_count
        code = """import sys
from lico_events.common import load
from lico_events.source import replay
replay(load(sys.argv[1]),load(sys.argv[2]))
assert 'torch' not in sys.modules and 'transformers' not in sys.modules"""
        subprocess.run([sys.executable, "-c", code, root / "source", p], check=True, env=env)

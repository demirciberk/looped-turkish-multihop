import json
import os
import random
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import analyze
import run
import trhop
from readout import per_pass_readout


def test_turkish_suffixes():
    assert [trhop.genitive(n) for n in ("Ayşe", "Murat", "Umut", "Ceren", "Leyla", "Nur")] == \
        ["Ayşe'nin", "Murat'ın", "Umut'un", "Ceren'in", "Leyla'nın", "Nur'un"]
    assert [trhop.copula(n) for n in ("Ayşe", "Murat", "Umut", "Elif", "Okan", "Zeynep")] == \
        ["Ayşe'dir", "Murat'tır", "Umut'tur", "Elif'tir", "Okan'dır", "Zeynep'tir"]
    assert [trhop.genitive_possessed(r[0]) for r in trhop.RELATIONS] == \
        ["öğretmeninin", "komşusunun", "doktorunun", "avukatının", "müdürünün", "kuzeninin"]


def test_items_are_answerable_and_unique():
    rng = random.Random(1)
    for hops in range(1, 6):
        for _ in range(200):
            it = trhop.make_item(rng, hops)
            facts = {(a, r): b for a, r, b in it["facts"]}
            assert len(facts) == len(it["facts"]) == 24
            cur = it["start"]
            for r in it["rels"]:
                cur = facts[(cur, r)]
            assert it["options"][it["gold"]] == cur and len(set(it["options"])) == 5


def test_question_order():
    assert trhop.question("tr", "Ayşe", [0, 1]) == "Ayşe'nin öğretmeninin komşusu kimdir?"
    assert trhop.question("en_poss", "Ayşe", [0, 1]) == "Who is Ayşe's teacher's neighbour?"
    assert trhop.question("en_of", "Ayşe", [0, 1]) == "Who is the neighbour of the teacher of Ayşe?"


@pytest.fixture(scope="module")
def tiny():
    from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM
    torch.manual_seed(0)
    cfg = Inkling2LoopTextConfig(
        vocab_size=300, unpadded_vocab_size=300, hidden_size=32, num_hidden_layers=24, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=8,
        moe_intermediate_size=16, n_routed_experts=8, num_experts_per_tok=2, sliding_window_size=8, eos_token_id=1)
    m = Inkling2LoopForCausalLM(cfg).eval()
    with torch.no_grad():                    # zero-initialised gates would make all passes look alike
        for n, p in m.named_parameters():
            if "message" in n:
                p.normal_(0, 0.5)
    return m


def test_readout_equals_native_pass_counts(tiny):
    x = torch.randint(2, 300, (1, 30))       # longer than the sliding window
    ours, rel = per_pass_readout(tiny, x, 5)
    native = []
    for t in range(1, 6):
        tiny.model.config.loop_num_passes = t
        with torch.no_grad():
            native.append(tiny(input_ids=x, use_cache=False).logits[0, -1])
    tiny.model.config.loop_num_passes = 3
    native = torch.stack(native)
    assert (native[0] - native[1]).abs().max() > 1e-3
    torch.testing.assert_close(ours[0], native, atol=1e-5, rtol=1e-5)
    assert rel.shape == (1, 5) and (rel[0, 1:] > 0).all()


def test_left_padding_does_not_change_the_readout(tiny):
    short, long = torch.randint(2, 300, (1, 19)), torch.randint(2, 300, (1, 30))
    x = torch.cat([torch.cat([torch.zeros(1, 11, dtype=torch.long), short], 1), long])
    mask = torch.ones_like(x)
    mask[0, :11] = 0
    both, rel = per_pass_readout(tiny, x, 5, mask)
    for row, alone in ((0, short), (1, long)):
        want, want_rel = per_pass_readout(tiny, alone, 5)
        torch.testing.assert_close(both[row], want[0], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(rel[row, 1:], want_rel[0, 1:], atol=1e-4, rtol=1e-4)


def test_resume_drops_a_broken_last_line(tmp_path):
    p = tmp_path / "o.jsonl"
    p.write_text('{"id": "a", "form": "tr"}\n{"id": "b", "fo')
    assert run.done_ids(str(p)) == {("a", "tr")}
    assert p.read_text() == '{"id": "a", "form": "tr"}\n'


def test_exit_costs():
    assert analyze.cost(1, True) == 24          # same as one fixed pass
    assert analyze.cost(2, True) == 42          # two passes, two codas
    assert analyze.cost(2, False) == 36         # hidden-state rule: one coda
    assert analyze.cost(5, False) == 72


def test_analysis_runs(tmp_path):
    rng = random.Random(0)
    path = tmp_path / "r.jsonl"
    with open(path, "w") as f:
        for i in range(60):
            for form in trhop.FORMS:
                logp = [torch.log_softmax(torch.tensor([rng.gauss(0, 1) for _ in range(5)]), 0).tolist() for _ in range(5)]
                f.write(json.dumps({"id": str(i), "task": "lookup", "form": form, "hops": 1 + i % 5, "gold": 0,
                                    "passes": [1, 2, 3, 4, 5], "logp": logp,
                                    "rel_change": [None] + [rng.random() for _ in range(4)]}) + "\n")
    items = analyze.load([path])
    np_rng = analyze.np.random.default_rng(0)
    assert "botrule" in analyze.passes_table(items, [1, 2, 3, 4, 5], np_rng)
    assert "hidden & EN" in analyze.exit_table(items, 5, 0.01)
    analyze.figure(items, [1, 2, 3, 4, 5], tmp_path / "f.pdf")
    assert (tmp_path / "f.pdf").stat().st_size > 1000


def test_hidden_file_completes_server_runs(tmp_path):
    """Server runs hold one pass count per file and no hidden-state change; hidden.jsonl adds it."""
    base = {"id": "a", "task": "lookup", "form": "tr", "hops": 1, "gold": 0}
    paths = [tmp_path / f"t{t}.jsonl" for t in (1, 2)] + [tmp_path / "hidden.jsonl"]
    for t in (1, 2):
        paths[t - 1].write_text(json.dumps({**base, "passes": [t], "logp": [[-0.1 * t, -3]], "rel_change": [None]}) + "\n")
    paths[2].write_text(json.dumps({**base, "passes": [1, 2], "logp": [None, None], "rel_change": [None, 0.5]}) + "\n")
    for order in (paths, paths[::-1]):
        (it,) = analyze.load(order)
        assert it["logp"] == {1: [-0.1, -3], 2: [-0.2, -3]} and it["rel"] == {2: 0.5}
        assert analyze.signals(it, 2)["hidden"] == 0.5


def test_fixed_mix_interpolates_between_pass_counts():
    items = [{"logp": {t: [0, -9] if t >= k else [-9, 0] for t in range(1, 6)}, "gold": 0} for k in (1, 3, 5, 5)]
    assert analyze.fixed_mix(items, 48, 5).mean() == 0.5            # exactly three passes
    assert analyze.fixed_mix(items, 66, 5).mean() == 0.75           # half four, half five
    assert analyze.fixed_mix(items, 72, 5).mean() == 1.0

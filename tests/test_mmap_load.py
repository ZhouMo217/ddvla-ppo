import torch

from ddvla_ppo.mmap_load import install


def test_mmap_load_roundtrip_into_bf16(tmp_path):
    path = tmp_path / "w.pt"
    sd = {"w": torch.randn(4, 4, dtype=torch.float32)}
    torch.save(sd, path)
    install()
    install()  # idempotent
    loaded = torch.load(str(path))
    model = torch.nn.Linear(4, 4, bias=False).to(torch.bfloat16)
    model.load_state_dict({"weight": loaded["w"]})
    assert torch.equal(model.weight, sd["w"].to(torch.bfloat16))
